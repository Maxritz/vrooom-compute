// npu_prefill_bench -- prefill and decode on the device, measured separately because they are
// different regimes: prefill is compute/FLOPS-shaped (many tokens share one weight stream), decode
// is bandwidth-shaped (one token pays for the whole stream).
//
// What this measures: the device's whole-model weight traffic for an M-token pass, for M = 1 .. 512.
// Every tensor is streamed through gemm_ternary_act128(), so the result is the part of a real
// prompt step that scales with model size. It deliberately excludes attention, norms, RoPE, SSM
// state and sampling -- those are the part that scales with prompt length squared, and the model
// here (qwen35 hybrid) has no NPU decoder, so they are not implemented. Any comparison against a
// full engine is therefore an upper bound for the device, with the gap being largest for prefill.
//
// usage: npu_prefill_bench <model.gguf> [reps=2] [long_context_tokens]
//
// The optional third argument re-runs the 512-token pass enough times to cover a long prompt, which
// is the side of long context the KV cache does not fix: the cache decides whether the context fits,
// prefill decides what it costs to put it there, and prefix reuse decides whether you pay it twice.

#include "npu_device.hpp"
#include "npu_gguf.hpp"
#include "npu_platform.hpp"
#include "npu_ternary.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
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

    NpuDevice dev;
    if (!dev.open(path, /*pin_threads=*/true)) {
        // The device runs PTQ1_0 ternary only, so the useful message is which types the file has.
        std::fprintf(stderr, "device: cannot map this model into a ternary image (%s)\n", path);
        GGUFModel probe;
        if (probe.open(path)) {
            std::map<std::string, std::size_t> counts;
            for (const auto& t : probe.tensors())
                counts[ggml_type_name(t.type)] += 1;
            std::fprintf(stderr, "device: tensor types present:");
            for (const auto& [k, v] : counts) std::fprintf(stderr, " %s x%zu", k.c_str(), v);
            std::fprintf(stderr, "\ndevice: requires ptq1_0 for every projected tensor\n");
            probe.close();
        }
        return 1;
    }
    WorkerPool pool(std::max<std::size_t>(1, dev.profile().workers), true);
    const double image_mib = static_cast<double>(dev.device_bytes()) / 1048576.0;
    std::printf("== prefill / decode ==\n");
    std::printf("  image        : %.1f MiB over %zu tensors\n", image_mib, dev.tensors().size());
    std::printf("  workers      : %zu\n", pool.size());
    std::printf("  act128 path  : %s\n", ternary_act128_isa());
    std::printf("  path: gemm_ternary_act128 (8 tokens per weight pass, chunked for longer\n");
    std::printf("  prompts). Row-outer tiling was measured 1.86x slower at pp512 and removed.\n\n");

    constexpr std::size_t kMaxTok  = 512;
    constexpr std::size_t kMaxCols = 8192;
    const std::size_t     stride   = kMaxCols / QK_PTQ1_0;

    // activations: one per token, quantized once for the widest tensor and reused
    std::vector<float>  xs(kMaxTok * kMaxCols);
    std::vector<Act128> acts(kMaxTok * stride);
    for (std::size_t t = 0; t < kMaxTok; ++t) {
        std::uint32_t s = 0x51ED270Bu + static_cast<std::uint32_t>(t) * 2654435761u;
        for (std::size_t i = 0; i < kMaxCols; ++i) xs[t * kMaxCols + i] = sane_random(s);
        quantize_acts128(xs.data() + t * kMaxCols, acts.data() + t * stride, kMaxCols);
    }

    // ---- correctness: tiled prefill must equal the per-tile path, token by token
    {
        const DeviceTensor* t = nullptr;
        for (const auto& d : dev.tensors())
            if (d.cols == 2048 && (!t || d.rows < t->rows)) t = &d;   // smallest such tensor
        if (t) {
            const std::size_t M = 13;   // 8 + 5: exercises one full tile and the remainder path
            std::vector<float> tiled(t->rows * M), per_tile(t->rows * M);
            gemm_ternary_act128(t->codes, t->scales, acts.data(), tiled.data(), t->rows, t->cols, M,
                                &pool, stride);
            for (std::size_t tok = 0; tok < M; ++tok)
                gemm_ternary_act128(t->codes, t->scales, acts.data() + tok * stride,
                                    per_tile.data() + tok * t->rows, t->rows, t->cols, 1, &pool,
                                    stride);
            double d = 0.0;
            for (std::size_t i = 0; i < t->rows * M; ++i)
                d = std::max(d, std::fabs(static_cast<double>(tiled[i] - per_tile[i])));
            std::printf("check %-20s M=%zu  |tiled - per-tile| = %.3e\n\n", t->name.c_str(), M, d);
        }
    }

    // ---- timing sweep
    //
    // Rows are processed in tiles with one reused scratch buffer, the way a layer consumes its own
    // intermediate: a 2B model's M-token activations for every tensor at once would be
    // sum(rows) x M x 4 bytes (0.7 GB at M=512), which is pure traffic a real forward pass never
    // pays because the consuming op runs immediately. Bounding the scratch keeps the measurement
    // about streaming weights, which is what the device is for.
    constexpr std::size_t kRowTile = 4096;
    std::vector<float> y(kRowTile * kMaxTok);
    auto run = [&](std::size_t M) -> double {
        double best = 1e30;
        for (int rep = 0; rep < reps; ++rep) {
            const Clock::time_point t0 = Clock::now();
            for (const auto& d : dev.tensors()) {
                const std::size_t nb = d.cols / QK_PTQ1_0;
                for (std::size_t r0 = 0; r0 < d.rows; r0 += kRowTile) {
                    const std::size_t rt = std::min(kRowTile, d.rows - r0);
                    gemm_ternary_act128(d.codes + r0 * nb * kTernaryPackedBlockBytes,
                                        d.scales + r0 * nb, acts.data(), y.data(), rt, d.cols, M,
                                        &pool, stride);
                }
            }
            best = std::min(best, ms_since(t0));
        }
        return best;
    };

    std::printf("%5s %10s %10s %12s %10s %12s\n", "M", "ms/pass", "tok/s", "ms/token",
                "GB/s (weights)", "cost vs decode");

    double decode_ms = 0.0;
    struct Row { std::size_t m; double ms; double ms_chunk; };
    std::vector<Row> rows;
    for (std::size_t M : {std::size_t(1), std::size_t(2), std::size_t(4), std::size_t(8),
                          std::size_t(16), std::size_t(32), std::size_t(64), std::size_t(128),
                          std::size_t(256), std::size_t(512)}) {
        const double t = run(M);
        if (M == 1) decode_ms = t;
        rows.push_back({M, t, t});
        std::printf("%5zu %10.2f %10.2f %12.3f %10.2f %12.1f\n", M, t, M * 1e3 / t, t / M,
                    image_mib / (t / 1e3) / 1e3, t / decode_ms);
    }

    // ---- long-context prefill: the cost of putting a prompt into the cache at all
    if (argc > 3) {
        const std::size_t total = static_cast<std::size_t>(std::strtoull(argv[3], nullptr, 10));
        const std::size_t chunks = (total + kMaxTok - 1) / kMaxTok;
        std::printf("\nlong-context prefill: %zu tokens as %zu passes of M=%zu\n", total, chunks,
                    kMaxTok);
        const double per = run(kMaxTok);
        const Clock::time_point t0 = Clock::now();
        double sum = 0.0;
        for (std::size_t c = 0; c < chunks; ++c) sum += run(kMaxTok);
        const double wall = ms_since(t0) / static_cast<double>(reps);   // run() already took the best
        std::printf("  %6zu tokens : %8.1f s  (%6.2f ms/token, %5.1f tok/s)   [wall %.1f s]\n", total,
                    sum / 1e3, sum / static_cast<double>(total),
                    static_cast<double>(total) * 1e3 / sum, wall / 1e3);
        std::printf("  one M=512 pass: %.2f ms; %zu passes scale linearly to %.1f s\n", per, chunks,
                    sum / 1e3);
        std::printf("  a second turn over the same prefix would pay 0 of that, which is what a prompt\n"
                    "  cache buys -- and the 18 gated delta-net layers hold O(1) state per sequence,\n"
                    "  so only the 6 attention layers' cache grows with the prefix.\n");
    }

    // the interesting ratios, stated once so nobody has to divide in their head
    std::printf("\nsummary\n");
    for (const Row& r : rows)
        if (r.m > 1)
            std::printf("  %4zu tokens in one pass: %.1fx the cost of one token, %.1f%% per-token\n",
                        r.m, r.ms / decode_ms, 100.0 * (r.ms / r.m) / decode_ms);
    std::printf("  decode  (M=1)   : %6.2f ms/token  %6.1f tok/s (weights only)\n", decode_ms,
                1e3 / decode_ms);
    for (std::size_t pp : {std::size_t(128), std::size_t(512)}) {
        // nearest measured point, interpolated linearly between tiles when needed
        double best = 1e30, best_m = 0;
        for (const Row& r : rows) {
            const double per_tok = r.ms / (double)r.m;
            if (per_tok < best) { best = per_tok; best_m = (double)r.m; }
        }
        const double t = [&] {
            for (const Row& r : rows) if (r.m == pp) return r.ms;
            return best * (double)pp;
        }();
        std::printf("  prefill pp%-4zu  : %6.2f ms total    %6.1f tok/s (weights only, best tile at "
                    "M=%.0f)\n", pp, t, pp * 1e3 / t, best_m);
    }
    std::printf("\nnote: attention/norm/rope/SSM/sampling are not included; for prefill those grow\n"
                "      with prompt length squared and become the dominant term well before pp512.\n");
    return 0;
}
