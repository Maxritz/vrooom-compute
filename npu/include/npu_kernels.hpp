#pragma once
// Public API for the Zen 3 (wave = 8, AVX2+FMA+F16C) C++20 LLM kernels.
// Uses S3TC-style fixed-stride block quantization (Q8_0, Q4_0).

#include "npu_pool.hpp"
#include <cstddef>
#include <cstdint>

namespace npu {

// S3TC-style fixed-stride quantized blocks (O(1) random row/block access)
inline constexpr std::size_t QK8_0 = 32;
struct BlockQ8_0 {
    float scale;             // 4 bytes (simple v1; GGML uses fp16)
    std::int8_t qs[QK8_0];   // 32 bytes
};
static_assert(sizeof(BlockQ8_0) == 36, "Unexpected BlockQ8_0 size");

inline constexpr std::size_t QK4_0 = 32;
struct BlockQ4_0 {
    float scale;                  // 4 bytes
    std::uint8_t qs[QK4_0 / 2];   // 16 bytes (2x signed 4-bit nibbles offset by 8)
};
static_assert(sizeof(BlockQ4_0) == 20, "Unexpected BlockQ4_0 size");

// Quantize a float32 vector/matrix row into Q8_0 / Q4_0 blocks.
void quantize_q8_0(const float* src, BlockQ8_0* dst, std::size_t n_elements) noexcept;
void quantize_q4_0(const float* src, BlockQ4_0* dst, std::size_t n_elements) noexcept;

// Decode GEMV: y[rows] = W[rows, cols] * x[cols]
// cols must be a multiple of 32.
void gemv_q8_0(const BlockQ8_0* W, const float* x, float* y,
               std::size_t rows, std::size_t cols, WorkerPool* pool = nullptr) noexcept;

void gemv_q4_0(const BlockQ4_0* W, const float* x, float* y,
               std::size_t rows, std::size_t cols, WorkerPool* pool = nullptr) noexcept;

// Prefill GEMM: C[M, N] = A[M, K] * B[N, K]^T  (row-major A, row-major B)
void gemm_f32(const float* A, const float* B, float* C,
              std::size_t M, std::size_t N, std::size_t K, WorkerPool* pool = nullptr) noexcept;

// Core Transformer ops (wave = 8 AVX2+FMA)
void rms_norm(const float* x, const float* weight, float* out,
              std::size_t n, float eps = 1e-5f) noexcept;

void rope_inplace(float* x, std::size_t head_dim, std::size_t pos,
                  float theta_base = 10000.0f) noexcept;

void swiglu(const float* gate, const float* up, float* out, std::size_t n) noexcept;

void softmax_inplace(float* x, std::size_t n) noexcept;

// Single-token causal GQA attention (query head h attends to kv_head = h / group_size).
// q: [n_heads, head_dim], k_cache/v_cache: [seq_len, n_kv_heads, head_dim]
void gqa_attention_decode(const float* q, const float* k_cache, const float* v_cache,
                          float* out, std::size_t n_heads, std::size_t n_kv_heads,
                          std::size_t seq_len, std::size_t head_dim,
                          WorkerPool* pool = nullptr) noexcept;

} // namespace npu
