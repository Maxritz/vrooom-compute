// npu_batch_bench -- measure the sweep, then price continuous batching with the measurement.
//
// Decode throughput on this device is `bytes / bandwidth`, so the only lever left is how many
// sequences share the sweep that was going to happen anyway. This binary:
//
//   1. runs the whole model's tensors through gemm_ternary() with 1..8 tokens and times it
//      (no decoder -- a sweep is all a decoder does to the weights),
//   2. least-squares fits SweepCost{base_ms, per_seq_ms} to those timings,
//   3. drives ContinuousBatcher with that cost so the aggregate tok/s is priced by this machine,
//      not by a spreadsheet.
//
// usage: npu_batch_bench <model.gguf> [requests=8] [prompt=128] [max_new=64]

#include "npu_batch.hpp"
#include "npu_device.hpp"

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

// One whole-model sweep carrying `nt` tokens. Activations are quantized once outside the timer.
double time_sweep(const NpuDevice& dev, std::size_t nt, WorkerPool& pool, int reps) {
    constexpr std::size_t kMaxCols = 8192;
    std::vector<std::vector<BlockQ8_0>>    ab(nt);
    std::vector<std::vector<std::int32_t>> as(nt);
    std::vector<ActQ8>                     acts(nt);
    std::vector<float>                     xs(nt * kMaxCols);
    for (std::size_t t = 0; t < nt; ++t) {
        std::uint32_t s = 12345u + static_cast<std::uint32_t>(t) * 7919u;
        for (std::size_t i = 0; i < kMaxCols; ++i) xs[t * kMaxCols + i] = sane_random(s);
        ab[t].assign(kMaxCols / QK8_0, BlockQ8_0{});
        as[t].assign(kMaxCols / QK8_0, 0);
        acts[t] = ActQ8{ab[t].data(), as[t].data()};
        quantize_acts(xs.data() + t * kMaxCols, acts[t], kMaxCols);
    }
    std::vector<std::vector<float>> y(nt);
    for (auto& v : y) v.resize(1 << 16);

    double best = 1e30;
    for (int rep = 0; rep < reps; ++rep) {
        const Clock::time_point t0 = Clock::now();
        for (const auto& d : dev.tensors()) {
            if (y[0].size() < d.rows * nt) for (auto& v : y) v.resize(d.rows * nt);
            gemm_ternary(d.codes, d.scales, acts.data(), y[0].data(), d.rows, d.cols, nt, &pool);
        }
        best = std::min(best, ms_since(t0));
    }
    return best;
}

// Fit base + per_seq*(n-1) to the measured points.
SweepCost fit_cost(const std::vector<double>& ms, std::size_t npts) {
    double sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (std::size_t i = 0; i < npts; ++i) {
        const double x = static_cast<double>(i), yy = ms[i];
        sx += x; sy += yy; sxx += x * x; sxy += x * yy;
    }
    const double n = static_cast<double>(npts);
    const double den = n * sxx - sx * sx;
    SweepCost c;
    if (den == 0.0) { c.base_ms = npts ? ms[0] : 0.0; return c; }
    c.per_seq_ms = (n * sxy - sx * sy) / den;
    c.base_ms    = (sy - c.per_seq_ms * sx) / n;
    if (c.base_ms < 0.0) c.base_ms = 0.0;
    if (c.per_seq_ms < 0.0) c.per_seq_ms = 0.0;
    return c;
}

// Drive one configuration to completion; every slot produces its max_new tokens.
struct RunResult { double ms; std::uint64_t decode; std::uint64_t prefill; std::uint64_t ticks; };

RunResult simulate(const SweepCost& cost, std::size_t max_batch, std::size_t prefill_chunk,
                   std::size_t requests, std::size_t prompt, std::size_t max_new) {
    ContinuousBatcher batcher(max_batch, prefill_chunk, cost);
    for (std::size_t i = 0; i < requests; ++i)
        batcher.submit(static_cast<std::uint32_t>(prompt), static_cast<std::uint32_t>(max_new));
    while (batcher.running()) {
        const TickInfo& t = batcher.step();
        for (SeqSlot* s : batcher.batch())
            if (s->prefill_complete() && s->generated < s->max_new) batcher.on_token(s->id);
        if (t.tokens == 0) break;  // nothing left to do
    }
    const BatchStats& st = batcher.stats();
    return RunResult{st.ms, st.decode_tokens, st.prefill_tokens, st.ticks};
}

} // namespace

int main(int argc, char** argv) {
    const char* path     = argc > 1 ? argv[1] : "/tmp/models/Ternary-Bonsai-2-2B-PTQ1_0.gguf";
    const std::size_t nreq = argc > 2 ? static_cast<std::size_t>(std::atoi(argv[2])) : 8;
    const std::size_t plen = argc > 3 ? static_cast<std::size_t>(std::atoi(argv[3])) : 128;
    const std::size_t mnew = argc > 4 ? static_cast<std::size_t>(std::atoi(argv[4])) : 64;

    NpuDevice dev;
    if (!dev.open(path)) { std::fprintf(stderr, "cannot open %s\n", path); return 1; }
    print_profile(dev.profile());
    std::printf("device image: %.1f MiB over %zu tensors\n\n",
                static_cast<double>(dev.device_bytes()) / 1048576.0, dev.tensors().size());

    WorkerPool pool(std::max<std::size_t>(1, dev.profile().workers), true);

    // ---- 1. what does a sweep cost with 1..8 tokens in it
    std::printf("-- sweep cost, N tokens per sweep --\n");
    std::vector<double> ms(kMTokens);
    for (std::size_t nt = 1; nt <= kMTokens; ++nt) {
        ms[nt - 1] = time_sweep(dev, nt, pool, 3);
        std::printf("   N=%zu  %7.2f ms   (%5.1f tok/s if it were 1 token each)\n", nt, ms[nt - 1],
                    nt * 1e3 / ms[nt - 1]);
    }
    const SweepCost cost = fit_cost(ms, kMTokens);
    std::printf("fitted: base %.2f ms + %.2f ms per extra sequence\n\n", cost.base_ms,
                cost.per_seq_ms);

    // ---- 2. price the scheduling policy with that cost
    std::printf("-- %zu requests, prompt %zu, max_new %zu, prefill chunk 64 --\n", nreq, plen, mnew);
    std::printf("%-9s %10s %10s %12s %10s\n", "max_batch", "wall ms", "tok/s", "prefill tok", "ticks");
    double base_tps = 0.0;
    std::vector<RunResult> res;
    for (std::size_t mb : {std::size_t(1), std::size_t(2), std::size_t(4), std::size_t(8)}) {
        RunResult r = simulate(cost, mb, 64, nreq, plen, mnew);
        res.push_back(r);
        const double tps = r.decode * 1e3 / r.ms;
        if (mb == 1) base_tps = tps;
        std::printf("%-9zu %10.1f %10.2f %12llu %10llu   %s%.2fx\n", mb, r.ms, tps,
                    static_cast<unsigned long long>(r.prefill),
                    static_cast<unsigned long long>(r.ticks), mb == 1 ? "  " : "  ",
                    base_tps > 0 ? tps / base_tps : 1.0);
    }

    // ---- 3. the honest counterfactual: run the requests one after another
    {
        std::printf("\nsequential (one stream at a time):\n");
        double wall = 0.0;
        std::uint64_t dec = 0;
        for (std::size_t i = 0; i < nreq; ++i) {
            RunResult r = simulate(cost, 1, 64, 1, plen, mnew);
            wall += r.ms; dec += r.decode;
        }
        std::printf("   %.1f ms, %llu tokens, %.2f tok/s\n", wall,
                    static_cast<unsigned long long>(dec), dec * 1e3 / wall);
    }
    return 0;
}
