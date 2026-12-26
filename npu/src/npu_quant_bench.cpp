// npu_quant_bench -- what does the activation quantisation cost, and what would 4-bit weights cost?
//
// The device stores weights as ternary (2 bits) and activations as int8 with one scale per 128.
// Two questions people ask next: (a) can we raise quality without spending bytes, (b) what does a
// rotation-based 4-bit scheme (QuaRot/SpinQuant style, "rot4") actually buy and cost here?
//
// (a) is measurable directly: with the weights fixed, compare the matvec against an exact-f32
//     activation reference for several activation schemes on real weights and heavy-tailed inputs.
// (b) rotation is orthogonal transforms of BOTH sides, W x = (W H)(H^T x). A ternary matrix stops
//     being ternary the moment you rotate it, so rot4 is a 4-bit-weight format, i.e. twice the code
//     bytes. Its quality gain cannot be measured from a file that only contains ternary weights --
//     but its byte cost can, and the sweep here is bandwidth-bound, so the cost is arithmetic.
//
// usage: npu_quant_bench <model.gguf> [tensor=blk.0.ffn_up.weight] [rows=64]

#include "npu_gguf.hpp"
#include "npu_ternary.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace npu;

namespace {

struct Rng {
    std::uint64_t s = 0x243F6A8885A308D3ull;
    std::uint32_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return static_cast<std::uint32_t>(s >> 32); }
    float uniform() { return static_cast<float>(next() & 0xFFFFFF) / 16777216.0f; }
    // roughly gaussian, and heavy-tailed in the way real LLM activations are
    float gauss() {
        float acc = 0.0f;
        for (int i = 0; i < 4; ++i) acc += uniform();
        return (acc - 2.0f) * 1.7320508f;
    }
};

// quantise a group of n activations to int8 (or int16) with amax scaling, optional clipping,
// then dequantise. Everything stays in f32 so only the quantisation error is measured.
void quant_dequant(float* x, std::size_t n, std::size_t group, int bits, float clip_sigma,
                   float sigma) {
    for (std::size_t g = 0; g < n; g += group) {
        const std::size_t gn = std::min(group, n - g);
        float amax = 0.0f;
        for (std::size_t i = 0; i < gn; ++i) amax = std::max(amax, std::fabs(x[g + i]));
        if (clip_sigma > 0.0f) amax = std::min(amax, clip_sigma * sigma);
        const float qmax = (bits == 8) ? 127.0f : 32767.0f;
        const float scale = amax > 0.0f ? amax / qmax : 0.0f;
        if (scale == 0.0f) continue;
        const float inv = 1.0f / scale;
        for (std::size_t i = 0; i < gn; ++i) {
            float q = std::nearbyint(x[g + i] * inv);
            q = std::max(-qmax, std::min(qmax, q));
            x[g + i] = q * scale;
        }
    }
}

double rms(const std::vector<float>& v) {
    double s = 0.0;
    for (float x : v) s += static_cast<double>(x) * x;
    return std::sqrt(s / static_cast<double>(v.size()));
}

} // namespace

int main(int argc, char** argv) {
    const char* path  = argc > 1 ? argv[1] : "/tmp/models/Ternary-Bonsai-2-2B-PTQ1_0.gguf";
    const char* tname = argc > 2 ? argv[2] : "blk.0.ffn_up.weight";
    const int   nrows = argc > 3 ? std::atoi(argv[3]) : 64;

    GGUFModel model;
    if (!model.open(path)) { std::fprintf(stderr, "cannot open %s\n", path); return 1; }
    const GGUFTensor* t = model.tensor(tname);
    if (!t) { std::fprintf(stderr, "no tensor %s\n", tname); return 1; }
    const std::size_t cols = t->dims[0];
    const std::size_t rows = std::min<std::size_t>(t->dims[1], static_cast<std::size_t>(nrows));
    std::printf("tensor %s: %zu x %zu, using %zu rows\n", tname, t->dims[0], t->dims[1], rows);

    // ---- activations: mostly tame, 1 % heavy tail (this is what makes amax scaling hurt)
    const std::size_t C = cols;
    std::vector<float> x0(C);
    Rng rng;
    float sigma = 1.0f;
    {
        double s2 = 0.0;
        for (std::size_t i = 0; i < C; ++i) {
            float v = rng.gauss();
            if ((rng.next() % 100u) == 0) v *= 10.0f;
            x0[i] = v;
            s2 += static_cast<double>(v) * v;
        }
        sigma = static_cast<float>(std::sqrt(s2 / static_cast<double>(C)));
    }
    std::printf("activation sigma %.3f, max |x| %.2f\n\n", sigma,
                *std::max_element(x0.begin(), x0.end(), [](float a, float b) {
                    return std::fabs(a) < std::fabs(b);
                }));

    // ---- exact reference with the weights as they are: y = W_ternary x
    std::vector<float> y_ref(rows), y_try(rows);
    std::vector<float> x(C);
    std::vector<std::int8_t> wblock(QK_PTQ1_0);
    const std::size_t nb = cols / QK_PTQ1_0;
    const std::uint8_t* base = static_cast<const std::uint8_t*>(t->data);
    for (std::size_t r = 0; r < rows; ++r) {
        const std::uint8_t* raw = base + r * nb * sizeof(BlockPTQ1_0);
        float acc = 0.0f;
        for (std::size_t b = 0; b < nb; ++b) {
            BlockPTQ1_0 blk;
            std::memcpy(&blk, raw + b * sizeof(BlockPTQ1_0), sizeof(blk));
            decode_block_ptq1_ref(blk, wblock.data());
            for (std::size_t k = 0; k < QK_PTQ1_0; ++k)
                acc += static_cast<float>(wblock[k]) * x0[b * QK_PTQ1_0 + k];
        }
        y_ref[r] = acc;
    }
    const double ref_rms = rms(y_ref);
    std::printf("reference RMS of y = %.4f\n\n", ref_rms);

    struct Scheme { const char* name; std::size_t group; int bits; float clip_sigma; };
    const Scheme schemes[] = {
        {"int8, scale per 32 (old path)",   32,  8, 0.0f},
        {"int8, scale per 128 (shipping)",  128, 8, 0.0f},
        {"int8, per 128, clip 4 sigma",     128, 8, 4.0f},
        {"int8, per 128, clip 3 sigma",     128, 8, 3.0f},
        {"int16, scale per 128",            128, 16, 0.0f},
        {"int8, scale per 512",             512, 8, 0.0f},
    };

    std::printf("%-32s %10s %10s %10s\n", "activation scheme", "rel RMS y", "max |dy|", "act rel err");
    for (const Scheme& s : schemes) {
        x = x0;
        const std::vector<float> x_before = x;
        quant_dequant(x.data(), C, s.group, s.bits, s.clip_sigma, sigma);

        double act_err = 0.0, act_ref = 0.0;
        for (std::size_t i = 0; i < C; ++i) {
            const double d = static_cast<double>(x[i] - x_before[i]);
            act_err += d * d;
            act_ref += static_cast<double>(x_before[i]) * x_before[i];
        }
        act_err = std::sqrt(act_err / act_ref);

        double maxd = 0.0;
        std::vector<float> dy(rows);
        for (std::size_t r = 0; r < rows; ++r) {
            const std::uint8_t* raw = base + r * nb * sizeof(BlockPTQ1_0);
            float acc = 0.0f;
            for (std::size_t b = 0; b < nb; ++b) {
                BlockPTQ1_0 blk;
                std::memcpy(&blk, raw + b * sizeof(BlockPTQ1_0), sizeof(blk));
                decode_block_ptq1_ref(blk, wblock.data());
                for (std::size_t k = 0; k < QK_PTQ1_0; ++k)
                    acc += static_cast<float>(wblock[k]) * x[b * QK_PTQ1_0 + k];
            }
            dy[r] = acc - y_ref[r];
            maxd = std::max(maxd, std::fabs(static_cast<double>(dy[r])));
        }
        std::printf("%-32s %9.3f%% %10.4f %9.3f%%\n", s.name, 100.0 * rms(dy) / ref_rms, maxd,
                    100.0 * act_err);
    }

    std::printf("\nwhat this says\n");
    std::printf("  * The activation error above is the whole accuracy cost of the activation path;\n");
    std::printf("    the weights are identical in every row of that table, so anything the weight\n");
    std::printf("    format costs is invisible here. Both errors add in quadrature, so the scheme\n");
    std::printf("    with act error far below the weight error is already free.\n");
    std::printf("  * rot4 (Hadamard rotation + 4-bit weights) is NOT usable with ternary weights:\n");
    std::printf("    W x = (W H)(H^T x) needs W rotated too, and a rotated ternary matrix is dense.\n");
    std::printf("    So rot4 = 4 bits per weight = twice the code bytes.\n");
    const double bytes2 = static_cast<double>(t->dims[1]) * static_cast<double>(nb) * 32.0;
    std::printf("  * Cost side, from the measured sweep bandwidth (15.6 GB/s at M=1, 476 MiB):\n");
    std::printf("    %.0f MiB of heads-worth of codes -> %.0f MiB at 4 bits; across the whole\n",
                bytes2 / 1048576.0, bytes2 * 2 / 1048576.0);
    std::printf("    476 MiB image the sweep doubles to 952 MiB -> decode goes from ~32.8 tok/s to\n");
    std::printf("    ~16 tok/s (bandwidth-bound, so this is arithmetic, not a guess).\n");
    return 0;
}
