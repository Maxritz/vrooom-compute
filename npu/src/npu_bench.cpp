#include "npu_arena.hpp"
#include "npu_kernels.hpp"
#include "npu_pool.hpp"
#include "npu_ring.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using Clock = std::chrono::steady_clock;

int main() {
    std::printf("VROOOM Virtual NPU (Zen 3 wave=8, C++20, Win11/Linux)\n");

    npu::WorkerPool pool(0, /*pin_threads=*/true);
    std::printf("Workers: %zu (64 KiB private LDS each)\n", pool.size());

    // 1. Bounded Arena & Command Ring smoke test (96 MiB to hold 64 MiB float matrix + vectors)
    npu::BoundedArena arena(96ull * 1024 * 1024);
    npu::CommandRing ring;
    npu::CommandPacket pkt{};
    pkt.op = npu::OpCode::GemvQ8_0;
    const bool pushed = ring.try_push(pkt);
    npu::CommandPacket out_pkt{};
    const bool popped = ring.try_pop(out_pkt);
    std::printf("Arena valid: %s (%zu MiB) | Ring push/pop: %s/%s | Packet bytes: %zu\n",
                arena.valid() ? "yes" : "no",
                arena.capacity() / (1024 * 1024),
                pushed ? "ok" : "fail",
                popped ? "ok" : "fail",
                sizeof(npu::CommandPacket));

    // 2. Benchmark Q8_0 and Q4_0 GEMV (4096 x 4096 — typical 7B/8B linear layer)
    constexpr std::size_t ROWS = 4096;
    constexpr std::size_t COLS = 4096;
    constexpr int ITERS = 20;

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    float* Wf = arena.alloc_array<float>(ROWS * COLS);
    float* x  = arena.alloc_array<float>(COLS);
    float* y8 = arena.alloc_array<float>(ROWS);
    float* y4 = arena.alloc_array<float>(ROWS);
    std::vector<npu::BlockQ8_0> W8(ROWS * (COLS / npu::QK8_0));
    std::vector<npu::BlockQ4_0> W4(ROWS * (COLS / npu::QK4_0));

    for (std::size_t i = 0; i < COLS; ++i) x[i] = dist(rng);
    for (std::size_t i = 0; i < ROWS * COLS; ++i) Wf[i] = dist(rng);
    npu::quantize_q8_0(Wf, W8.data(), ROWS * COLS);
    npu::quantize_q4_0(Wf, W4.data(), ROWS * COLS);

    // Warmup
    npu::gemv_q8_0(W8.data(), x, y8, ROWS, COLS, &pool);
    npu::gemv_q4_0(W4.data(), x, y4, ROWS, COLS, &pool);

    auto t0 = Clock::now();
    for (int i = 0; i < ITERS; ++i) npu::gemv_q8_0(W8.data(), x, y8, ROWS, COLS, &pool);
    auto t1 = Clock::now();
    const double q8_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / ITERS;
    const double q8_gbps = (static_cast<double>(W8.size() * sizeof(npu::BlockQ8_0)) / 1e9) / (q8_ms / 1e3);

    t0 = Clock::now();
    for (int i = 0; i < ITERS; ++i) npu::gemv_q4_0(W4.data(), x, y4, ROWS, COLS, &pool);
    t1 = Clock::now();
    const double q4_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / ITERS;
    const double q4_gbps = (static_cast<double>(W4.size() * sizeof(npu::BlockQ4_0)) / 1e9) / (q4_ms / 1e3);

    std::printf("Q8_0 GEMV 4096x4096: %.3f ms (%.2f GB/s) | y[0]=%.4f\n", q8_ms, q8_gbps, y8[0]);
    std::printf("Q4_0 GEMV 4096x4096: %.3f ms (%.2f GB/s) | y[0]=%.4f\n", q4_ms, q4_gbps, y4[0]);

    // 3. Smoke check RMSNorm, RoPE, SwiGLU, GQA Attention
    npu::rms_norm(x, x, y8, 128);
    npu::rope_inplace(y8, 128, 7);
    npu::swiglu(x, x, y4, 128);
    std::vector<float> q(8 * 64, 0.1f), k(32 * 2 * 64, 0.1f), v(32 * 2 * 64, 0.2f), aout(8 * 64, 0.0f);
    npu::gqa_attention_decode(q.data(), k.data(), v.data(), aout.data(), 8, 2, 32, 64, &pool);
    std::printf("Ops check: rms[0]=%.4f swiglu[0]=%.4f attn[0]=%.4f\n", y8[0], y4[0], aout[0]);
    return 0;
}
