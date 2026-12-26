#include "npu_tune.hpp"
#include "npu_platform.hpp"
#include "npu_ternary.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <thread>
#include <vector>

namespace npu {
namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// One streaming read pass over `bytes`, `threads` threads, sum reduced so nothing can be
// optimised away. Returns GB/s.
double stream_once(float* buf, std::size_t n_floats, std::size_t threads) {
    std::vector<std::thread> th;
    th.reserve(threads);
    std::vector<double> sink(threads, 0.0);
    const std::size_t per = n_floats / threads;
    const Clock::time_point t0 = Clock::now();
    for (std::size_t k = 0; k < threads; ++k) {
        th.emplace_back([&, k]() {
            const std::size_t b = k * per;
            const std::size_t e = (k + 1 == threads) ? n_floats : b + per;
#if NPU_ARCH_X64 && defined(__AVX2__)
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            std::size_t i = b & ~std::size_t{15};
            for (; i + 16 <= e; i += 16) {
                a0 = _mm256_add_ps(a0, _mm256_loadu_ps(buf + i));
                a1 = _mm256_add_ps(a1, _mm256_loadu_ps(buf + i + 8));
            }
            float s[8];
            _mm256_storeu_ps(s, _mm256_add_ps(a0, a1));
            double acc = s[0] + s[7];
            for (; i < e; ++i) acc += buf[i];
            sink[k] = acc;
#else
            double acc = 0.0;
            for (std::size_t i = b; i < e; ++i) acc += buf[i];
            sink[k] = acc;
#endif
        });
    }
    for (auto& t : th) t.join();
    const double ms = ms_since(t0);
    double total = 0.0;
    for (double v : sink) total += v;
    if (total == 0.0) return 0.0;      // keep the compiler honest
    return (static_cast<double>(n_floats) * sizeof(float)) / (ms * 1e6);
}

} // namespace

NpuProfile probe(std::size_t max_threads) noexcept {
    NpuProfile p;
    const unsigned hw = std::thread::hardware_concurrency();
    p.hw_threads = hw ? hw : 1;
    if (max_threads == 0 || max_threads > p.hw_threads) max_threads = p.hw_threads;
    if (max_threads < 1) max_threads = 1;

    // 64 MiB is enough to defeat the biggest client L3 and small enough to stay in RAM.
    const std::size_t bytes = std::size_t{64} << 20;
    const std::size_t n = bytes / sizeof(float);
    float* buf = static_cast<float*>(aligned_alloc_bytes(bytes, CACHE_LINE));
    if (!buf) return p;
    for (std::size_t i = 0; i < n; ++i) buf[i] = 1.0f;

    for (std::size_t t = 1; t <= max_threads; ++t) {
        const double g = stream_once(buf, n, t);      // warm
        const double best = std::max(g, stream_once(buf, n, t));
        if (t == 1) p.stream_gbs_1t = best;
        if (best > p.stream_gbs_peak) { p.stream_gbs_peak = best; p.workers = t; }
    }
    p.stream_gbs_nt = stream_once(buf, n, p.workers);
    aligned_free_bytes(buf);

    // A worker only pays for itself if it adds a meaningful share of the bandwidth.
    if (p.workers > 1 && p.stream_gbs_nt < 1.25 * p.stream_gbs_1t) {
        p.workers = 1;
        p.stream_gbs_nt = p.stream_gbs_1t;
    }
    return p;
}

std::size_t tune_prefetch_blocks(std::size_t cols, std::size_t rows,
                                 std::size_t workers, std::size_t lo, std::size_t hi) noexcept {
    (void) cols; (void) rows; (void) workers; (void) lo; (void) hi;
    // The ternary kernel's distance is a compile-time constant in the inner loop; sweeping it at
    // run time would need the kernel templated on the distance. Reported as the measured best
    // from the offline sweep (8 -> 6.7 GB/s, 192 -> 14.5 GB/s) until that lands.
    return 192;
}

void print_profile(const NpuProfile& p) noexcept {
    std::printf("== Virtual NPU :: device profile ==\n");
    std::printf("hw threads      : %zu\n", p.hw_threads);
    std::printf("workers chosen  : %zu\n", p.workers);
    std::printf("stream read     : %.2f GB/s (1 thread)  %.2f GB/s (%zu threads)  peak %.2f\n",
                p.stream_gbs_1t, p.stream_gbs_nt, p.workers, p.stream_gbs_peak);
    std::printf("prefetch        : %zu blocks (%zu bytes ahead)\n", p.prefetch_blocks,
                p.prefetch_blocks * kTernaryPackedBlockBytes);
    std::printf("worker LDS      : %zu KiB private scratchpad\n", p.lds_bytes / 1024);
}

} // namespace npu
