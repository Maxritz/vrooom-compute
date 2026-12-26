// npu_head_bench — does screening the LM head actually pay on Zen 3?
//
// The head is the one matvec whose entire row set must be visited for a single token, so it is the
// natural target for "read fewer bytes". This bench pins the two questions down separately:
//
//   1. time  — screened vs exact, split into coarse / fine / selection
//   2. quality — how often the screened argmax is the exact argmax, over several activations
//
// It exists because the answer on a small-vocabulary tied-embedding model is not obvious: a row of
// 2048 weights is only 16 packed blocks, so a strided preview has almost nothing to average over.
//
// usage: npu_head_bench <model.gguf> [tensor=token_embd.weight] [activations=8]

#include "npu_gguf.hpp"
#include "npu_head.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace npu;
using Clock = std::chrono::steady_clock;

static double since(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

// deterministic xorshift: no NaNs, no size_t modular trickery
struct Rng {
    std::uint64_t s = 0x9E3779B97F4A7C15ull;
    std::uint32_t next() {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        return static_cast<std::uint32_t>(s >> 32);
    }
    float unit() { return static_cast<float>(next() & 0xFFFFFF) / 16777216.0f; }
};

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <model.gguf> [tensor] [n_activations]\n", argv[0]);
        return 2;
    }
    const char* path = argv[1];
    const char* name = argc > 2 ? argv[2] : "token_embd.weight";
    const int   nact = argc > 3 ? std::atoi(argv[3]) : 8;

    GGUFModel model;
    if (!model.open(path)) { std::fprintf(stderr, "cannot open %s\n", path); return 1; }
    const GGUFTensor* t = model.tensor(name);
    if (!t) { std::fprintf(stderr, "no tensor %s\n", name); return 1; }

    const std::size_t cols = t->dims[0];      // hidden
    const std::size_t rows = t->dims[1];      // vocab
    std::printf("head %s: %zu x %zu  blocks/row %zu\n", name, rows, cols, cols / QK_PTQ1_0);

    std::vector<std::uint8_t>  codes(ternary_packed_bytes(rows, cols));
    std::vector<std::uint16_t> scales(ternary_scale_count(rows, cols));
    const Clock::time_point tp = Clock::now();
    pack_ternary_panels(reinterpret_cast<const BlockPTQ1_0*>(t->data), cols / QK_PTQ1_0,
                        codes.data(), scales.data(), rows, cols, nullptr);
    std::printf("packed %.1f MiB in %.3f s\n",
                static_cast<double>(codes.size() + scales.size() * 2) / (1 << 20), since(tp) / 1e3);

    std::vector<float>        x(cols), ref(rows), got(rows), scratch(rows);
    std::vector<BlockQ8_0>    ab(cols / 32);
    std::vector<std::int32_t> as(cols / 32);
    ActQ8 acts{ab.data(), as.data()};

    WorkerPool pool(std::thread::hardware_concurrency() ? std::thread::hardware_concurrency() : 2u,
                    true);

    struct Cfg { const char* tag; std::size_t step; bool contig; };
    const Cfg cfgs[] = {
        {"contig  /16", 16, true},  {"contig  /8", 8, true},   {"contig  /4", 4, true},
        {"strided /16", 16, false}, {"strided /8", 8, false},  {"strided /4", 4, false},
    };
    constexpr std::size_t kShortlist = 4096;

    double t_full = 0.0, bytes_full = 0.0;
    std::vector<double>     t_cfg(sizeof(cfgs) / sizeof(cfgs[0]), 0.0);
    std::vector<std::size_t> hit(sizeof(cfgs) / sizeof(cfgs[0]), 0);

    Rng rng;
    for (int a = 0; a < nact; ++a) {
        for (std::size_t i = 0; i < cols; ++i) x[i] = rng.unit() * 2.0f - 1.0f;
        quantize_acts(x.data(), acts, cols);

        Clock::time_point t0 = Clock::now();
        lm_head_full(codes.data(), scales.data(), acts, ref.data(), rows, cols, &pool);
        t_full += since(t0);
        bytes_full = static_cast<double>(rows) * (static_cast<double>(cols / QK_PTQ1_0) *
                                                  kTernaryPackedBlockBytes +
                                                  2.0);

        std::size_t want = 0;
        for (std::size_t r = 1; r < rows; ++r) if (ref[r] > ref[want]) want = r;

        for (std::size_t c = 0; c < sizeof(cfgs) / sizeof(cfgs[0]); ++c) {
            HeadScreenConfig cfg;
            cfg.shortlist          = kShortlist;
            cfg.preview_step       = cfgs[c].step;
            cfg.preview_contiguous = cfgs[c].contig;
            t0 = Clock::now();
            LmHeadResult r = lm_head_screened(codes.data(), scales.data(), acts, got.data(), rows,
                                              cols, cfg, scratch.data(), &pool);
            t_cfg[c] += since(t0);
            std::size_t best = 0;
            for (std::size_t i = 1; i < rows; ++i) if (got[i] > got[best]) best = i;
            if (best == want) ++hit[c];
            if (a == 0)
                std::printf("  %-11s reads %5.1f%%  coarse %6.3f  fine %6.3f  shortlist %zu\n",
                            cfgs[c].tag, 100.0 * static_cast<double>(r.bytes_read) / bytes_full,
                            r.coarse_ms, r.fine_ms, r.shortlisted);
        }
    }

    std::printf("\n%-12s %9s %9s %8s\n", "path", "ms/token", "speedup", "top-1");
    std::printf("%-12s %9.3f %9s %8s\n", "exact", t_full / nact, "1.00x", "-");
    for (std::size_t c = 0; c < sizeof(cfgs) / sizeof(cfgs[0]); ++c) {
        std::printf("%-12s %9.3f %8.2fx %5zu/%-2d\n", cfgs[c].tag, t_cfg[c] / nact,
                    t_full / (t_cfg[c] ? t_cfg[c] : 1.0), hit[c], nact);
    }
    return 0;
}
