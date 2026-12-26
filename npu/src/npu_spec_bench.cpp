// npu_spec_bench -- the two things that actually move tokens/s on a bandwidth-bound device.
//
//   1. Multi-token passes. A single weight sweep is the floor on decode latency, so the only way
//      past it is to put several tokens through one sweep (MTP / EAGLE-3 / tree verify). This
//      measures what a sweep costs when it carries 1..8 tokens, and what that is worth at a given
//      draft acceptance rate.
//   2. The screened output head. On a tied-embedding ternary model the head is ~22% of the sweep
//      and only a few of its ~250k logits can win, so most of those bytes are wasted.
//
// Both are device-side primitives here, not frontend features: gemm_ternary() and
// lm_head_screened().

#include "npu_device.hpp"
#include "npu_draft.hpp"
#include "npu_head.hpp"
#include "npu_sampling.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace npu;
using Clock = std::chrono::steady_clock;

namespace {

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}
double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}
float sane_random(std::uint32_t& s) {
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    return static_cast<float>(static_cast<int>(s % 2001u) - 1000) / 1000.0f;
}

} // namespace

int main(int argc, char** argv) {
    const char* path = argc > 1 ? argv[1] : "/tmp/models/Ternary-Bonsai-2-2B-PTQ1_0.gguf";

    NpuDevice dev;
    if (!dev.open(path)) { std::fprintf(stderr, "cannot open %s\n", path); return 1; }
    print_profile(dev.profile());
    std::printf("device image: %.1f MiB over %zu tensors\n\n",
                static_cast<double>(dev.device_bytes()) / 1048576.0, dev.tensors().size());

    WorkerPool pool(std::max<std::size_t>(1, dev.profile().workers), true);
    const std::size_t max_cols = 8192;
    std::vector<float> xbuf(kMTokens * max_cols);
    std::vector<std::uint32_t> seed_src(kMTokens);
    for (std::size_t t = 0; t < kMTokens; ++t) seed_src[t] = 1000u + static_cast<std::uint32_t>(t) * 7919u;

    // =========================================================================================
    // 1. one sweep, N tokens
    // =========================================================================================
    std::printf("-- one weight sweep, N tokens through it --\n");
    std::printf("   (a sweep is the decode floor: 1 token per sweep = no speculation)\n");

    std::vector<double> sweep_ms(kMTokens + 1, 0.0);
    for (std::size_t nt = 1; nt <= kMTokens; ++nt) {
        std::vector<double> times;
        for (int rep = 0; rep < 5; ++rep) {
            // activations: one per token, quantized once, reused by every tensor
            std::vector<ActQ8> acts(nt);
            std::vector<std::vector<BlockQ8_0>> ab(nt);
            std::vector<std::vector<std::int32_t>> as(nt);
            std::vector<float> xs(nt * max_cols);
            for (std::size_t t = 0; t < nt; ++t) {
                std::uint32_t s = seed_src[t];
                for (std::size_t i = 0; i < max_cols; ++i) xs[t * max_cols + i] = sane_random(s);
            }
            for (std::size_t t = 0; t < nt; ++t) {
                ab[t].resize(max_cols / QK8_0);
                as[t].resize(max_cols / QK8_0);
                acts[t] = ActQ8{ab[t].data(), as[t].data()};
                quantize_acts(xs.data() + t * max_cols, acts[t], max_cols);
            }
            const Clock::time_point t0 = Clock::now();
            for (const auto& d : dev.tensors()) {
                std::vector<float> y(d.rows * nt);
                gemm_ternary(d.codes, d.scales, acts.data(), y.data(), d.rows, d.cols, nt, &pool);
            }
            if (rep > 0) times.push_back(ms_since(t0));
        }
        sweep_ms[nt] = median(times);
        const double tps = (sweep_ms[nt] > 0.0) ? 1000.0 * static_cast<double>(nt) / sweep_ms[nt] : 0.0;
        const double per_tok_ms = nt ? sweep_ms[nt] / static_cast<double>(nt) : 0.0;
        std::printf("   %zu token%s : sweep %7.2f ms  %6.3f ms/token  %6.1f tok/s  "
                    "(%.2fx vs 1 token)\n",
                    nt, nt == 1 ? " " : "s", sweep_ms[nt], per_tok_ms, tps,
                    sweep_ms[1] > 0.0 ? sweep_ms[1] / sweep_ms[nt] : 0.0);
    }

    // What that means with a real acceptance rate (Veltra reports tau ~ 2.8-2.9 accepted tokens).
    std::printf("\n   projection at a realistic acceptance rate (a = accepted / drafted):\n");
    for (double a : {0.5, 0.7, 0.9}) {
        double best = 0.0; std::size_t best_nt = 1;
        for (std::size_t nt = 2; nt <= kMTokens; ++nt) {
            const double tokens_per_sweep = 1.0 + a * static_cast<double>(nt - 1);
            const double tps = 1000.0 * tokens_per_sweep / sweep_ms[nt];
            if (tps > best) { best = tps; best_nt = nt; }
        }
        const double base = 1000.0 / sweep_ms[1];
        std::printf("     accept %.1f -> best at %zu tokens: %6.1f tok/s  (%.2fx over 1 token/%.1f tok/s)\n",
                    a, best_nt, best, best / base, base);
    }

    // =========================================================================================
    // 2. screened output head
    // =========================================================================================
    std::printf("\n-- screened output head --\n");
    const DeviceTensor* head = dev.tensor("token_embd.weight");
    if (!head) head = dev.tensor("output.weight");
    if (head) {
        std::printf("   head %zu x %zu, %.1f MiB (%.0f%% of the device image)\n",
                    head->rows, head->cols, static_cast<double>(head->bytes) / 1048576.0,
                    100.0 * static_cast<double>(head->bytes) / static_cast<double>(dev.device_bytes()));

        std::vector<float> x(head->cols), full(head->rows), scr(head->rows);
        std::vector<double> t_full, t_scr;
        std::size_t agree = 0, trials = 0;
        for (int trial = 0; trial < 6; ++trial) {
            std::uint32_t s = 4242u + static_cast<std::uint32_t>(trial) * 131u;
            for (std::size_t i = 0; i < head->cols; ++i) x[i] = sane_random(s);

            const Clock::time_point t0 = Clock::now();
            dev.lm_head(head->name, x.data(), full.data(), HeadScreenConfig{}, false);
            t_full.push_back(ms_since(t0));

            HeadScreenConfig cfg;
            cfg.shortlist = 4096;
            cfg.preview_step = 8;
            const Clock::time_point t1 = Clock::now();
            const LmHeadResult r = dev.lm_head(head->name, x.data(), scr.data(), cfg, true);
            t_scr.push_back(ms_since(t1));

            const std::size_t a1 = argmax(full.data(), full.size());
            const std::size_t a2 = argmax(scr.data(), scr.size());
            agree += (a1 == a2) ? 1 : 0;
            ++trials;
            if (trial == 0)
                std::printf("   bytes: full %.1f MiB vs screened %.1f MiB (%.0f%%), shortlist %zu rows\n",
                            static_cast<double>(r.bytes_full) / 1048576.0,
                            static_cast<double>(r.bytes_read) / 1048576.0,
                            100.0 * static_cast<double>(r.bytes_read) / static_cast<double>(r.bytes_full),
                            r.shortlisted);
        }
        const double mf = median(t_full), ms = median(t_scr);
        std::printf("   time : full %.2f ms vs screened %.2f ms  -> %.2fx\n", mf, ms, mf / ms);
        std::printf("   top-1 agreement with the exact head: %zu/%zu%s\n", agree, trials,
                    agree == trials ? "  (exact winner every time on this model)"
                                    : "  (screening is approximate -- see npu_head.hpp)");
    }

    // =========================================================================================
    // 3. n-gram drafter (no model, no weights, just the sequence so far)
    // =========================================================================================
    std::printf("\n-- n-gram drafter (L3-free, no model) --\n");
    {
        NGramDrafter drafter(3, 5);
        // A sequence that repeats a block: the shape of code edits, tables, and long documents.
        std::vector<std::uint32_t> seq;
        for (int rep = 0; rep < 6; ++rep)
            for (std::uint32_t t = 100; t < 148; ++t) seq.push_back(t);
        std::size_t proposed = 0, correct = 0, steps = 0;
        for (std::size_t i = 0; i + 1 < seq.size(); ++i) {
            drafter.append(seq[i]);
            const std::vector<std::uint32_t> draft = drafter.propose();
            if (draft.empty()) continue;
            ++steps;
            proposed += draft.size();
            for (std::size_t j = 0; j < draft.size() && i + 1 + j < seq.size(); ++j) {
                if (draft[j] == seq[i + 1 + j]) ++correct;
                else break;                      // acceptance stops at the first mismatch
            }
        }
        std::printf("   %zu steps drafted, %zu tokens proposed, %zu accepted (%.0f%% of draft)\n",
                    steps, proposed, correct, proposed ? 100.0 * static_cast<double>(correct) /
                                                          static_cast<double>(proposed) : 0.0);
        std::printf("   note: synthetic repeating sequence -- a best case, not a benchmark claim\n");
    }

    return 0;
}
