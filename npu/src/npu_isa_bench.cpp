// npu_isa_bench -- does DP4A (vpdpbusd) or a wider activation group actually speed the NPU up?
//
// Three sweep kernels over the same packed weights and the same threads:
//
//   actq8        vpmaddubsw + vpmaddwd, one scale per 32 activations, 4 converts per block
//                (the shipped path; the only one a Zen 3 CPU can run)
//   act128-fold  same instructions, activation group widened to the 128-weight block, so the four
//                planes share one convert and one fmadd
//   act128-vnni  vpdpbusd (DP4A's x86 spelling) with the same wide group: four planes accumulate
//                in one integer register. Needs AVX512-VNNI+VL (Ice Lake+, Zen 4/5) or AVX-VNNI.
//
// `cooperative matrix` has no CPU counterpart -- there is no MMA unit to cooperate over -- so the
// CPU analogue is register tiling over rows x tokens. That is what the N-token column measures:
// spreading one weight load over NT independent dependent chains. npu_spec_bench covers the
// token-count sweep in more detail.
//
// usage: npu_isa_bench <model.gguf> [reps=2]

#include "npu_device.hpp"
#include "npu_platform.hpp"
#include "npu_ternary.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace npu;
using Clock = std::chrono::steady_clock;

namespace {

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

float sane_random(std::uint32_t& s) {
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    return static_cast<float>(static_cast<int>(s % 2001u) - 1000) / 1000.0f;
}

} // namespace

int main(int argc, char** argv) {
    const char* path = argc > 1 ? argv[1] : "/tmp/models/Ternary-Bonsai-2-2B-PTQ1_0.gguf";
    const int reps   = argc > 2 ? std::atoi(argv[2]) : 2;

    const CpuCaps& caps = cpu_caps();
    std::printf("== ISA probe ==\n");
    std::printf("  avx2/fma/f16c/bmi2 : %d %d %d %d\n", caps.avx2, caps.fma, caps.f16c, caps.bmi2);
    std::printf("  avx512 f/bw/vl     : %d %d %d\n", caps.avx512f, caps.avx512bw, caps.avx512vl);
    std::printf("  avx512_vnni (DP4A) : %d\n", caps.avx512_vnni);
    std::printf("  avx_vnni (VEX)     : %d\n", caps.avx_vnni);
    std::printf("  act128 path        : %s\n\n", ternary_act128_isa());

    NpuDevice dev;
    if (!dev.open(path)) { std::fprintf(stderr, "cannot open %s\n", path); return 1; }
    WorkerPool pool(std::max<std::size_t>(1, dev.profile().workers), true);
    const double image_mib = static_cast<double>(dev.device_bytes()) / 1048576.0;
    std::printf("device image %.1f MiB, %zu tensors, %zu workers\n\n", image_mib,
                dev.tensors().size(), pool.size());

    constexpr std::size_t kMaxCols = 8192;
    constexpr std::size_t kMaxTok  = 8;

    // activations for up to 8 tokens, in both layouts
    std::vector<float> xs(kMaxTok * kMaxCols);
    for (std::size_t i = 0; i < xs.size(); ++i) {
        std::uint32_t s = 0x9E3779B9u + static_cast<std::uint32_t>(i) * 2654435761u;
        xs[i] = sane_random(s);
    }
    std::vector<std::vector<BlockQ8_0>>    ab(kMaxTok);
    std::vector<std::vector<std::int32_t>> as(kMaxTok);
    std::vector<ActQ8>   actq8(kMaxTok);
    std::vector<Act128>  act128(kMaxTok * (kMaxCols / QK_PTQ1_0));   // stride kMaxCols/128
    for (std::size_t t = 0; t < kMaxTok; ++t) {
        ab[t].assign(kMaxCols / 32, BlockQ8_0{});
        as[t].assign(kMaxCols / 32, 0);
        actq8[t] = ActQ8{ab[t].data(), as[t].data()};
        quantize_acts(xs.data() + t * kMaxCols, actq8[t], kMaxCols);
        quantize_acts128(xs.data() + t * kMaxCols, act128.data() + t * (kMaxCols / QK_PTQ1_0),
                         kMaxCols);
    }

    // The Act128 layout is token-major with stride nb = cols/128, so a tensor with fewer columns
    // than kMaxCols needs its own (denser) array. Built once per distinct column count.
    std::vector<std::pair<std::size_t, std::vector<Act128>>> act128_by_cols;
    auto acts128_for = [&](std::size_t cols) -> const Act128* {
        for (auto& e : act128_by_cols)
            if (e.first == cols) return e.second.data();
        act128_by_cols.emplace_back(cols, std::vector<Act128>(kMaxTok * (cols / QK_PTQ1_0)));
        auto& v = act128_by_cols.back().second;
        for (std::size_t t = 0; t < kMaxTok; ++t)
            quantize_acts128(xs.data() + t * kMaxCols, v.data() + t * (cols / QK_PTQ1_0), cols);
        return v.data();
    };
    for (const auto& d : dev.tensors()) acts128_for(d.cols);

    // ---- correctness: the wide-group kernels must be the same function, to quantisation error
    {
        const DeviceTensor* t = nullptr;
        for (const auto& d : dev.tensors())
            if (d.cols == 2048 && (!t || d.rows > t->rows)) t = &d;
        if (t) {
            for (std::size_t nt : {std::size_t(1), std::size_t(3), std::size_t(8)}) {
                std::vector<float> ref(t->rows * nt), got(t->rows * nt);
                gemm_ternary(t->codes, t->scales, actq8.data(), ref.data(), t->rows, t->cols, nt,
                             &pool);
                gemm_ternary_act128(t->codes, t->scales, acts128_for(t->cols), got.data(),
                                    t->rows, t->cols, nt, &pool);
                double d = 0.0, scale = 0.0;
                for (std::size_t i = 0; i < t->rows * nt; ++i) {
                    d = std::max(d, std::fabs(static_cast<double>(ref[i] - got[i])));
                    scale = std::max(scale, std::fabs(static_cast<double>(ref[i])));
                }
                std::printf("check %-18s nt=%zu  max|diff| %.2e  (max|y| %.3g, rel %.1e)\n",
                            t->name.c_str(), nt, d, scale, d / (scale > 0 ? scale : 1));
            }
        }
        std::printf("\n");
    }

    // ---- sweep timing
    std::vector<float> y(1 << 16);
    auto sweep = [&](std::size_t nt, int mode) -> double {
        double best = 1e30;
        for (int rep = 0; rep < reps; ++rep) {
            const Clock::time_point t0 = Clock::now();
            for (const auto& d : dev.tensors()) {
                if (y.size() < d.rows * nt) y.resize(d.rows * nt);
                switch (mode) {
                case 0:
                    gemm_ternary(d.codes, d.scales, actq8.data(), y.data(), d.rows, d.cols, nt, &pool);
                    break;
                case 1:
                    gemm_ternary_act128(d.codes, d.scales, acts128_for(d.cols), y.data(), d.rows,
                                        d.cols, nt, &pool);
                    break;
                default:
                    setenv("NPU_ISA_AVX2", "1", 1);
                    gemm_ternary_act128(d.codes, d.scales, acts128_for(d.cols), y.data(), d.rows,
                                        d.cols, nt, &pool);
                    unsetenv("NPU_ISA_AVX2");
                    break;
                }
            }
            best = std::min(best, ms_since(t0));
        }
        return best;
    };

    std::printf("%-14s %7s %9s %9s %9s %9s\n", "kernel", "tokens", "ms/sweep", "GB/s", "per tok",
                "speedup");
    bool have_vnni = std::strcmp(ternary_act128_isa(), "vpdpbusd") == 0;
    for (std::size_t nt : {std::size_t(1), std::size_t(2), std::size_t(4), std::size_t(8)}) {
        const double base = sweep(nt, 0);
        const double fold = sweep(nt, 2);
        std::printf("%-14s %7zu %9.2f %9.2f %9.2f %9s\n", "actq8 (shipped)", nt, base,
                    image_mib * 1048576.0 / (base * 1e6), base / static_cast<double>(nt), "1.00x");
        std::printf("%-14s %7zu %9.2f %9.2f %9.2f %8.2fx\n", "act128-fold", nt, fold,
                    image_mib * 1048576.0 / (fold * 1e6), fold / static_cast<double>(nt),
                    base / fold);
        if (have_vnni) {
            const double vnni = sweep(nt, 1);
            std::printf("%-14s %7zu %9.2f %9.2f %9.2f %8.2fx\n", "act128-vnni", nt, vnni,
                        image_mib * 1048576.0 / (vnni * 1e6), vnni / static_cast<double>(nt),
                        base / vnni);
        }
        std::printf("\n");
    }

    std::printf("notes\n");
    std::printf("  * actq8 is the baseline: per-32 activation scales force four converts per block.\n");
    std::printf("  * act128-fold is the only variant a Zen 3 CPU can execute (AVX2 only).\n");
    std::printf("  * act128-vnni needs vpdpbusd, which Zen 3 does not have; the row above only\n");
    std::printf("    appears on hosts that do (Ice Lake+/Zen 4/5 with AVX512-VNNI, or AVX-VNNI).\n");
    std::printf("  * per tok = ms/sweep divided by tokens carried: the device's real tok/s figure\n");
    std::printf("    is 1000/per tok when the sweep is the whole step.\n");
    return 0;
}
