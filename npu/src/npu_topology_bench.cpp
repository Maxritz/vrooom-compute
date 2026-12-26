// npu_topology_bench -- one NPU instance or several, grouped or per core?
//
// The question: if the device is instantiated once per core (each with its own activation scratch,
// output rows and command ring) instead of once with a cooperating worker pool, does aggregate
// throughput go up? Four shapes, same weights, same threads, same model:
//
//   grouped      one instance, both threads cooperate on one sequence's sweep   (what ships)
//   split-rows   two instances, one thread each, each takes half the rows of the same sweep
//   two-seq      two instances, one thread each, each runs a whole sweep for its own sequence,
//                at the same time. They read the SAME weights -- on a shared last-level cache,
//                the second instance should mostly hit rather than re-stream, which is the only
//                way "two NPUs sharing memory" can pay without doubling DRAM traffic.
//   two-seq-stag the same, but offset by half a sweep, to see how much of the win is the cache.
//
// Logical bytes are per-instance; unique bytes are what DRAM actually had to deliver. The gap
// between the two is the whole argument for grouping instances over sharing memory.
//
// usage: npu_topology_bench <model.gguf> [reps=3]

#include "npu_device.hpp"
#include "npu_platform.hpp"
#include "npu_ternary.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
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

constexpr std::size_t kMaxCols = 8192;

struct ActSet {
    std::vector<Act128> a;
    std::size_t stride = 0;
};

ActSet make_acts(std::size_t n_tokens) {
    ActSet s;
    s.stride = kMaxCols / QK_PTQ1_0;
    s.a.assign(n_tokens * s.stride, Act128{});
    std::vector<float> x(kMaxCols);
    for (std::size_t t = 0; t < n_tokens; ++t) {
        std::uint32_t seed = 0x9E3779B9u + static_cast<std::uint32_t>(t) * 2654435761u;
        for (std::size_t i = 0; i < kMaxCols; ++i) x[i] = sane_random(seed);
        quantize_acts128(x.data(), s.a.data() + t * s.stride, kMaxCols);
    }
    return s;
}

} // namespace

int main(int argc, char** argv) {
    const char* path = argc > 1 ? argv[1] : "/tmp/models/Ternary-Bonsai-2-2B-PTQ1_0.gguf";
    const int reps   = argc > 2 ? std::atoi(argv[2]) : 3;

    NpuDevice dev;
    if (!dev.open(path)) { std::fprintf(stderr, "cannot open %s\n", path); return 1; }
    const std::size_t threads = std::max<std::size_t>(1, dev.profile().workers);
    const double mib = static_cast<double>(dev.device_bytes()) / 1048576.0;
    std::printf("== topology ==\n");
    std::printf("  image      : %.1f MiB over %zu tensors\n", mib, dev.tensors().size());
    std::printf("  hw threads : %zu\n", threads);
    std::printf("  act path   : %s\n\n", ternary_act128_isa());

    const ActSet acts = make_acts(kMTokens);

    // ---- grouped: one instance, a cooperating pool (what npu_device does today)
    WorkerPool pool(threads, true);
    std::vector<float> y(1 << 16), y2(1 << 16);
    auto grouped_sweep = [&](std::size_t nt) {
        for (const auto& d : dev.tensors()) {
            if (y.size() < d.rows * nt) y.resize(d.rows * nt);
            gemm_ternary_act128(d.codes, d.scales, acts.a.data(), y.data(), d.rows, d.cols, nt,
                                &pool, acts.stride);
        }
    };
    auto time_grouped = [&](std::size_t nt) {
        double best = 1e30;
        for (int r = 0; r < reps; ++r) {
            const Clock::time_point t0 = Clock::now();
            grouped_sweep(nt);
            best = std::min(best, ms_since(t0));
        }
        return best;
    };

    // ---- single-threaded sweep, used by the multi-instance shapes
    auto st_sweep = [&](const ActSet& a, std::vector<float>& out, std::size_t nt,
                        std::size_t row_parity) {
        for (const auto& d : dev.tensors()) {
            if (out.size() < d.rows * nt) out.resize(d.rows * nt);
            const std::size_t nb = d.cols / QK_PTQ1_0;
            if (row_parity == 2) {                       // instance 0: first half, instance 1: rest
                const std::size_t half = d.rows / 2;
                const std::size_t r0 = 0, r1 = half;
                gemm_ternary_act128(d.codes, d.scales, a.a.data(), out.data(), r1 - r0, d.cols, nt,
                                    nullptr, a.stride);
            } else if (row_parity == 3) {
                const std::size_t half = d.rows / 2;
                gemm_ternary_act128(d.codes + half * nb * kTernaryPackedBlockBytes,
                                    d.scales + half * nb, a.a.data(), out.data(), d.rows - half,
                                    d.cols, nt, nullptr, a.stride);
            } else {
                gemm_ternary_act128(d.codes, d.scales, a.a.data(), out.data(), d.rows, d.cols, nt,
                                    nullptr, a.stride);
            }
        }
    };

    // ---- two instances, one thread each
    const ActSet acts_b = make_acts(kMTokens);
    auto time_two = [&](double stagger_ms, bool split_rows) {
        double best = 1e30;
        for (int r = 0; r < reps; ++r) {
            const Clock::time_point t0 = Clock::now();
            std::thread t1([&] {
                pin_current_thread_to_cpu(0);
                st_sweep(acts, y, 1, split_rows ? 2 : 0);
            });
            std::thread t2([&] {
                pin_current_thread_to_cpu(threads > 1 ? 1 : 0);
                // sleep only: the delay must not do work, or it measures contention with itself
                if (stagger_ms > 0.0)
                    std::this_thread::sleep_for(std::chrono::microseconds(
                        static_cast<long>(stagger_ms * 1000.0)));
                st_sweep(acts_b, y2, 1, split_rows ? 3 : 0);
            });
            t1.join(); t2.join();
            best = std::min(best, ms_since(t0));
        }
        return best;
    };

    // ---- the same two shapes through the device API, so the numbers are about the device and not
    // about a benchmark loop: grouped pool vs per-core instances with static row slices
    auto time_slice = [&](std::size_t n_inst) {
        double best = 1e30;
        for (int r = 0; r < reps; ++r) {
            const Clock::time_point t0 = Clock::now();
            std::vector<std::thread> ts;
            for (std::size_t i = 0; i < n_inst; ++i)
                ts.emplace_back([&, i] {
                    pin_current_thread_to_cpu(i);
                    std::vector<float> out(1 << 16);
                    dev.sweep_slice(i, n_inst,
                                    [&](const DeviceTensor& d, Act128* a, std::size_t nb) {
                                        (void)nb;
                                        std::memcpy(a, acts.a.data(), (d.cols / QK_PTQ1_0) * sizeof(Act128));
                                    },
                                    [&](const DeviceTensor& d) -> float* {
                                        std::size_t r0, r1;
                                        NpuDevice::slice_rows(d, i, n_inst, r0, r1);
                                        if (out.size() < r1 - r0) out.resize(r1 - r0);
                                        return out.data();
                                    });
                });
            for (auto& t : ts) t.join();
            best = std::min(best, ms_since(t0));
        }
        return best;
    };
    const double dev_group = time_grouped(1);
    const double dev_slice = time_slice(threads);
    std::printf("device API: grouped pool %.2f ms vs per-core slices %.2f ms -> %.2fx\n\n",
                dev_group, dev_slice, dev_group / dev_slice);

    const double g1   = time_grouped(1);
    const double g8   = time_grouped(kMTokens);
    const double two   = time_two(0.0, false);
    const double stag  = time_two(g1 * 0.5, false);   // half a sweep apart
    const double split = time_two(0.0, true);

    std::printf("%-26s %9s %11s %11s %11s\n", "shape", "ms", "tok/s/inst", "tok/s total",
                "logical GB/s");
    auto row = [&](const char* name, double ms, int inst, double logical_mib) {
        const double per = 1e3 / ms;                      // one sequence through its sweep
        std::printf("%-26s %9.2f %11.2f %11.2f %11.2f\n", name, ms, per,
                    inst > 1 ? inst * 1e3 / ms : per, logical_mib / (ms / 1e3) / 1e3);
    };
    row("grouped, 1 token", g1, 1, mib);
    row("grouped, 8 tokens", g8, 8, mib);
    row("split-rows, 2 instances", split, 1, mib);
    row("two-seq, 2 instances", two, 2, mib * 2);
    row("two-seq, staggered", stag, 2, mib * 2);

    std::printf("\nwhat it means\n");
    std::printf("  grouped decode      : %.1f tok/s on one sequence (%.1f tok/s aggregate with 8-token "
                "passes)\n", 1e3 / g1, 8e3 / g8);
    std::printf("  two instances       : %.1f tok/s aggregate, %.1f tok/s per sequence\n",
                2e3 / two, 1e3 / two);
    std::printf("  grouped vs two-seq  : %.2fx aggregate, %.2fx per-sequence latency\n",
                (2e3 / two) / (1e3 / g1), g1 / two);
    std::printf("  staggered / aligned : %.2fx  (less than 1 = the aligned pair was sharing cache)\n",
                stag / two);
    std::printf("  split-rows          : %.2fx vs grouped (1 token), %.2fx vs two instances\n",
                g1 / split, two / split);
    return 0;
}
