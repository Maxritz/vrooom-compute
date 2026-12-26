#include "npu_kernels.hpp"
#include "npu_platform.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace npu {
namespace {

#if NPU_ARCH_X64 && defined(__AVX2__)
inline float hsum_f32_avx2(__m256 v) noexcept {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s);
    __m128 sums = _mm_add_ps(s, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

// Fast expf approximation for AVX2 (Matrox fixed-point/poly spirit, ~1e-6 rel error).
inline __m256 fast_exp_avx2(__m256 x) noexcept {
    const __m256 log2e = _mm256_set1_ps(1.44269504089f);
    const __m256 c1 = _mm256_set1_ps(0.693359375f);
    const __m256 c2 = _mm256_set1_ps(-2.12194440e-4f);
    x = _mm256_max_ps(x, _mm256_set1_ps(-88.3762626647949f));
    x = _mm256_min_ps(x, _mm256_set1_ps(88.3762626647949f));
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    x = _mm256_fnmadd_ps(fx, c1, x);
    x = _mm256_fnmadd_ps(fx, c2, x);
    __m256 y = _mm256_set1_ps(1.9875691500e-4f);
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.3981999507e-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(8.3334519073e-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(4.1665795894e-2f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.6666665459e-1f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(5.0000001201e-1f));
    y = _mm256_fmadd_ps(y, _mm256_mul_ps(x, x), _mm256_add_ps(x, _mm256_set1_ps(1.0f)));
    __m256i emm0 = _mm256_cvtps_epi32(fx);
    emm0 = _mm256_add_epi32(emm0, _mm256_set1_epi32(0x7f));
    emm0 = _mm256_slli_epi32(emm0, 23);
    return _mm256_mul_ps(y, _mm256_castsi256_ps(emm0));
}
#endif

} // namespace

void quantize_q8_0(const float* src, BlockQ8_0* dst, std::size_t n_elements) noexcept {
    const std::size_t nb = n_elements / QK8_0;
    for (std::size_t b = 0; b < nb; ++b) {
        const float* x = src + b * QK8_0;
        float amax = 0.0f;
        for (std::size_t i = 0; i < QK8_0; ++i) {
            amax = std::max(amax, std::fabs(x[i]));
        }
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        dst[b].scale = d;
        for (std::size_t i = 0; i < QK8_0; ++i) {
            int q = static_cast<int>(std::lrintf(x[i] * id));
            q = std::clamp(q, -127, 127);
            dst[b].qs[i] = static_cast<std::int8_t>(q);
        }
    }
}

void quantize_q4_0(const float* src, BlockQ4_0* dst, std::size_t n_elements) noexcept {
    const std::size_t nb = n_elements / QK4_0;
    for (std::size_t b = 0; b < nb; ++b) {
        const float* x = src + b * QK4_0;
        float amax = 0.0f;
        float maxv = 0.0f;
        for (std::size_t i = 0; i < QK4_0; ++i) {
            const float a = std::fabs(x[i]);
            if (a > amax) { amax = a; maxv = x[i]; }
        }
        const float d = maxv / -8.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        dst[b].scale = d;
        for (std::size_t i = 0; i < QK4_0 / 2; ++i) {
            int q0 = static_cast<int>(std::truncf(x[i] * id + 8.5f));
            int q1 = static_cast<int>(std::truncf(x[i + QK4_0 / 2] * id + 8.5f));
            q0 = std::clamp(q0, 0, 15);
            q1 = std::clamp(q1, 0, 15);
            dst[b].qs[i] = static_cast<std::uint8_t>(q0 | (q1 << 4));
        }
    }
}

void gemv_q8_0(const BlockQ8_0* W, const float* x, float* y,
               std::size_t rows, std::size_t cols, WorkerPool* pool) noexcept {
    const std::size_t nb = cols / QK8_0;
    auto run_rows = [&](std::size_t r0, std::size_t r1, WorkerContext&) {
        for (std::size_t r = r0; r < r1; ++r) {
            const BlockQ8_0* row = W + r * nb;
            float sum = 0.0f;
#if NPU_ARCH_X64 && defined(__AVX2__)
            __m256 acc = _mm256_setzero_ps();
            for (std::size_t b = 0; b < nb; ++b) {
                if (b + 4 < nb) prefetch_t0(row + b + 4);
                const BlockQ8_0& blk = row[b];
                const float* xb = x + b * QK8_0;
                const __m256 vs = _mm256_set1_ps(blk.scale);

                // Decode 32x int8 into 4x wave=8 YMM float vectors and FMA
                __m256 q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk.qs + 0))));
                __m256 q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk.qs + 8))));
                __m256 q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk.qs + 16))));
                __m256 q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk.qs + 24))));

                __m256 dot = _mm256_mul_ps(q0, _mm256_loadu_ps(xb + 0));
                dot = _mm256_fmadd_ps(q1, _mm256_loadu_ps(xb + 8), dot);
                dot = _mm256_fmadd_ps(q2, _mm256_loadu_ps(xb + 16), dot);
                dot = _mm256_fmadd_ps(q3, _mm256_loadu_ps(xb + 24), dot);
                acc = _mm256_fmadd_ps(dot, vs, acc);
            }
            sum = hsum_f32_avx2(acc);
#else
            for (std::size_t b = 0; b < nb; ++b) {
                const BlockQ8_0& blk = row[b];
                const float* xb = x + b * QK8_0;
                float bsum = 0.0f;
                for (std::size_t i = 0; i < QK8_0; ++i) bsum += static_cast<float>(blk.qs[i]) * xb[i];
                sum += bsum * blk.scale;
            }
#endif
            y[r] = sum;
        }
    };

    if (pool && pool->size() > 1) {
        pool->parallel_for(rows, run_rows);
    } else {
        WorkerContext dummy{};
        run_rows(0, rows, dummy);
    }
}

void gemv_q4_0(const BlockQ4_0* W, const float* x, float* y,
               std::size_t rows, std::size_t cols, WorkerPool* pool) noexcept {
    const std::size_t nb = cols / QK4_0;
    auto run_rows = [&](std::size_t r0, std::size_t r1, WorkerContext&) {
        for (std::size_t r = r0; r < r1; ++r) {
            const BlockQ4_0* row = W + r * nb;
            float sum = 0.0f;
#if NPU_ARCH_X64 && defined(__AVX2__)
            __m256 acc = _mm256_setzero_ps();
            const __m128i mask_lo = _mm_set1_epi8(0x0F);
            const __m256i offset8 = _mm256_set1_epi32(8);
            for (std::size_t b = 0; b < nb; ++b) {
                if (b + 4 < nb) prefetch_t0(row + b + 4);
                const BlockQ4_0& blk = row[b];
                const float* xb = x + b * QK4_0;
                const __m256 vs = _mm256_set1_ps(blk.scale);

                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs));
                const __m128i lo = _mm_and_si128(raw, mask_lo);
                const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo);

                __m256 q0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(lo), offset8));
                __m256 q1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8)), offset8));
                __m256 q2 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(hi), offset8));
                __m256 q3 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8)), offset8));

                __m256 dot = _mm256_mul_ps(q0, _mm256_loadu_ps(xb + 0));
                dot = _mm256_fmadd_ps(q1, _mm256_loadu_ps(xb + 8), dot);
                dot = _mm256_fmadd_ps(q2, _mm256_loadu_ps(xb + 16), dot);
                dot = _mm256_fmadd_ps(q3, _mm256_loadu_ps(xb + 24), dot);
                acc = _mm256_fmadd_ps(dot, vs, acc);
            }
            sum = hsum_f32_avx2(acc);
#else
            for (std::size_t b = 0; b < nb; ++b) {
                const BlockQ4_0& blk = row[b];
                const float* xb = x + b * QK4_0;
                float bsum = 0.0f;
                for (std::size_t i = 0; i < QK4_0 / 2; ++i) {
                    const int v0 = static_cast<int>(blk.qs[i] & 0x0F) - 8;
                    const int v1 = static_cast<int>(blk.qs[i] >> 4) - 8;
                    bsum += static_cast<float>(v0) * xb[i] + static_cast<float>(v1) * xb[i + QK4_0 / 2];
                }
                sum += bsum * blk.scale;
            }
#endif
            y[r] = sum;
        }
    };

    if (pool && pool->size() > 1) {
        pool->parallel_for(rows, run_rows);
    } else {
        WorkerContext dummy{};
        run_rows(0, rows, dummy);
    }
}

void gemm_f32(const float* A, const float* B, float* C,
              std::size_t M, std::size_t N, std::size_t K, WorkerPool* pool) noexcept {
    auto run_m = [&](std::size_t m0, std::size_t m1, WorkerContext&) {
        for (std::size_t m = m0; m < m1; ++m) {
            const float* a_row = A + m * K;
            float* c_row = C + m * N;
            for (std::size_t n = 0; n < N; ++n) {
                const float* b_row = B + n * K;
#if NPU_ARCH_X64 && defined(__AVX2__)
                __m256 acc0 = _mm256_setzero_ps();
                __m256 acc1 = _mm256_setzero_ps();
                std::size_t k = 0;
                for (; k + 16 <= K; k += 16) {
                    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a_row + k), _mm256_loadu_ps(b_row + k), acc0);
                    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a_row + k + 8), _mm256_loadu_ps(b_row + k + 8), acc1);
                }
                float sum = hsum_f32_avx2(_mm256_add_ps(acc0, acc1));
                for (; k < K; ++k) sum += a_row[k] * b_row[k];
                c_row[n] = sum;
#else
                float sum = 0.0f;
                for (std::size_t k = 0; k < K; ++k) sum += a_row[k] * b_row[k];
                c_row[n] = sum;
#endif
            }
        }
    };

    if (pool && pool->size() > 1) {
        pool->parallel_for(M, run_m);
    } else {
        WorkerContext dummy{};
        run_m(0, M, dummy);
    }
}

void rms_norm(const float* x, const float* weight, float* out,
              std::size_t n, float eps) noexcept {
    float ss = 0.0f;
    std::size_t i = 0;
#if NPU_ARCH_X64 && defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        acc = _mm256_fmadd_ps(v, v, acc);
    }
    ss = hsum_f32_avx2(acc);
#endif
    for (; i < n; ++i) ss += x[i] * x[i];
    const float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);

    i = 0;
#if NPU_ARCH_X64 && defined(__AVX2__)
    const __m256 vinv = _mm256_set1_ps(inv);
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        __m256 w = _mm256_loadu_ps(weight + i);
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(v, vinv), w));
    }
#endif
    for (; i < n; ++i) out[i] = x[i] * inv * weight[i];
}

void rope_inplace(float* x, std::size_t head_dim, std::size_t pos, float theta_base) noexcept {
    for (std::size_t i = 0; i + 1 < head_dim; i += 2) {
        const float freq = 1.0f / std::pow(theta_base, static_cast<float>(i) / static_cast<float>(head_dim));
        const float angle = static_cast<float>(pos) * freq;
        const float c = std::cos(angle);
        const float s = std::sin(angle);
        const float x0 = x[i];
        const float x1 = x[i + 1];
        x[i]     = x0 * c - x1 * s;
        x[i + 1] = x0 * s + x1 * c;
    }
}

void swiglu(const float* gate, const float* up, float* out, std::size_t n) noexcept {
    std::size_t i = 0;
#if NPU_ARCH_X64 && defined(__AVX2__)
    const __m256 one = _mm256_set1_ps(1.0f);
    for (; i + 8 <= n; i += 8) {
        __m256 g = _mm256_loadu_ps(gate + i);
        __m256 u = _mm256_loadu_ps(up + i);
        __m256 sig = _mm256_div_ps(one, _mm256_add_ps(one, fast_exp_avx2(_mm256_sub_ps(_mm256_setzero_ps(), g))));
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(g, sig), u));
    }
#endif
    for (; i < n; ++i) {
        const float g = gate[i];
        const float silu = g / (1.0f + std::exp(-g));
        out[i] = silu * up[i];
    }
}

void softmax_inplace(float* x, std::size_t n) noexcept {
    if (n == 0) return;
    float maxv = x[0];
    for (std::size_t i = 1; i < n; ++i) {
        if (x[i] > maxv) maxv = x[i];
    }
    float sum = 0.0f;
    for (std::size_t i = 0; i < n; ++i) {
        x[i] = std::exp(x[i] - maxv);
        sum += x[i];
    }
    const float inv = 1.0f / sum;
    for (std::size_t i = 0; i < n; ++i) x[i] *= inv;
}

void gqa_attention_decode(const float* q, const float* k_cache, const float* v_cache,
                          float* out, std::size_t n_heads, std::size_t n_kv_heads,
                          std::size_t seq_len, std::size_t head_dim, WorkerPool* pool) noexcept {
    const std::size_t group_size = n_heads / n_kv_heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    auto run_heads = [&](std::size_t h0, std::size_t h1, WorkerContext& ctx) {
        // Use per-worker 64 KiB LDS scratchpad for scores (PowerVR ISP/TSP split!).
        const std::size_t max_scores = ctx.lds_bytes / sizeof(float);
        float* scores = reinterpret_cast<float*>(ctx.lds);
        const bool use_lds = (ctx.lds != nullptr && seq_len <= max_scores);

        for (std::size_t h = h0; h < h1; ++h) {
            const std::size_t kvh = h / group_size;
            const float* qh = q + h * head_dim;
            float* oh = out + h * head_dim;
            std::memset(oh, 0, head_dim * sizeof(float));

            if (!use_lds) {
                // Fallback online softmax when seq_len exceeds LDS capacity
                float m = -1e30f;
                float l = 0.0f;
                for (std::size_t t = 0; t < seq_len; ++t) {
                    const float* kt = k_cache + (t * n_kv_heads + kvh) * head_dim;
                    const float* vt = v_cache + (t * n_kv_heads + kvh) * head_dim;
                    float dot = 0.0f;
                    for (std::size_t d = 0; d < head_dim; ++d) dot += qh[d] * kt[d];
                    const float s = dot * scale;
                    const float m_new = std::max(m, s);
                    const float alpha = std::exp(m - m_new);
                    const float p = std::exp(s - m_new);
                    for (std::size_t d = 0; d < head_dim; ++d) oh[d] = oh[d] * alpha + p * vt[d];
                    l = l * alpha + p;
                    m = m_new;
                }
                const float inv_l = 1.0f / l;
                for (std::size_t d = 0; d < head_dim; ++d) oh[d] *= inv_l;
                continue;
            }

            // ISP pass: compute Q*K^T scores into L1/L2 LDS
            for (std::size_t t = 0; t < seq_len; ++t) {
                const float* kt = k_cache + (t * n_kv_heads + kvh) * head_dim;
                float dot = 0.0f;
                for (std::size_t d = 0; d < head_dim; ++d) dot += qh[d] * kt[d];
                scores[t] = dot * scale;
            }
            softmax_inplace(scores, seq_len);

            // TSP pass: accumulate V only for non-negligible attention weights (Kyro HSR skip)
            for (std::size_t t = 0; t < seq_len; ++t) {
                const float p = scores[t];
                if (p < 1e-6f) continue;
                const float* vt = v_cache + (t * n_kv_heads + kvh) * head_dim;
                for (std::size_t d = 0; d < head_dim; ++d) oh[d] += p * vt[d];
            }
        }
    };

    if (pool && pool->size() > 1) {
        pool->parallel_for(n_heads, run_heads);
    } else {
        WorkerContext dummy{};
        run_heads(0, n_heads, dummy);
    }
}

} // namespace npu
