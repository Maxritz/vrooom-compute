#pragma once
// Hardware probe / auto-tune.
//
// Decode is a bandwidth problem, so the two numbers that matter are "how fast can this machine
// stream weights" and "how many threads does it take to get there" -- and on a shared or
// down-clocked box neither matches the core count. Veltra ships `veltra tune` for exactly this;
// here it decides the worker count and the prefetch distance the kernels are invoked with.

#include <cstddef>
#include <cstdint>

namespace npu {

struct NpuProfile {
    std::size_t hw_threads      = 1;
    std::size_t workers         = 1;      // recommended pool size
    double      stream_gbs_1t   = 0.0;    // measured single-thread streaming read
    double      stream_gbs_nt   = 0.0;    // measured at `workers`
    double      stream_gbs_peak = 0.0;    // best across the sweep
    std::size_t prefetch_blocks = 192;    // measured best distance for the ternary kernels
    std::size_t lds_bytes       = 65536;
};

// Measure streaming read bandwidth for 1..hw threads and pick a worker count.
NpuProfile probe(std::size_t max_threads = 0) noexcept;

// Measure the ternary kernel's own prefetch distance best-of on synthetic panels.
std::size_t tune_prefetch_blocks(std::size_t cols, std::size_t rows,
                                 std::size_t workers, std::size_t lo = 8, std::size_t hi = 512) noexcept;

void print_profile(const NpuProfile& p) noexcept;

} // namespace npu
