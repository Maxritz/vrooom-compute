#include "npu_ternary.hpp"
#include "npu_platform.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>

#include <cstring>

namespace npu {
namespace {

// base-3 "successive decode": the n-th trit of a packed byte, as 0..2
inline std::uint8_t trit(std::uint8_t b, int n) noexcept {
    static const std::uint8_t pow3[5] = {1, 3, 9, 27, 81};
    const std::uint8_t v = static_cast<std::uint8_t>(b * pow3[n]);
    return static_cast<std::uint8_t>((static_cast<std::uint16_t>(v) * 3u) >> 8);
}

inline float f16_to_f32(std::uint16_t h) noexcept {
#if NPU_ARCH_X64 && (defined(__F16C__) || defined(_MSC_VER))
    return _cvtsh_ss(h);
#else
    // Portable IEEE-754 half -> float (used only when F16C is not compiled in).
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    std::uint32_t exp  = (h >> 10) & 0x1Fu;
    std::uint32_t mant = h & 0x3FFu;
    std::uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {                       // subnormal
            exp = 127 - 15 + 1;
            while ((mant & 0x400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x3FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
#endif
}

#if NPU_ARCH_X64 && defined(__AVX2__)
inline float hsum_f32(__m256 v) noexcept {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 s  = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s);
    __m128 sums = _mm_add_ps(s, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}
#endif

// remove the {+1} bias the packed codes carry: sum_s d_q8[s] * (sum of q8 in sub-block s)
void activation_bias(const ActQ8& act, std::size_t nb128, float* bias) noexcept {
    for (std::size_t b = 0; b < nb128; ++b) {
        float acc = 0.0f;
        for (int s = 0; s < 4; ++s) {
            const std::size_t k = b * 4 + static_cast<std::size_t>(s);
            acc += act.blocks[k].scale * static_cast<float>(act.sums[k]);
        }
        bias[b] = acc;
    }
}

} // namespace

void decode_block_ptq1_ref(const BlockPTQ1_0& b, std::int8_t out[QK_PTQ1_0]) noexcept {
    int o = 0;
    for (int n = 0; n < 5; ++n)
        for (int m = 0; m < 16; ++m) out[o++] = static_cast<std::int8_t>(trit(b.qs[m], n) - 1);
    for (int n = 0; n < 5; ++n)
        for (int m = 16; m < 24; ++m) out[o++] = static_cast<std::int8_t>(trit(b.qs[m], n) - 1);
    for (int n = 0; n < 4; ++n)
        for (int h = 0; h < 2; ++h) out[o++] = static_cast<std::int8_t>(trit(b.qh[h], n) - 1);
}

void quantize_acts(const float* x, ActQ8& acts, std::size_t cols) noexcept {
    const std::size_t nb = cols / QK8_0;
    quantize_q8_0(x, acts.blocks, cols);
    for (std::size_t b = 0; b < nb; ++b) {
        std::int32_t s = 0;
        for (std::size_t i = 0; i < QK8_0; ++i) s += acts.blocks[b].qs[i];
        acts.sums[b] = s;
    }
}

std::size_t ternary_packed_bytes(std::size_t rows, std::size_t cols) noexcept {
    return rows * (cols / QK_PTQ1_0) * kTernaryPackedBlockBytes;
}

std::size_t ternary_scale_count(std::size_t rows, std::size_t cols) noexcept {
    return rows * (cols / QK_PTQ1_0);
}

void pack_ternary_panels(const BlockPTQ1_0* src, std::size_t nb,
                         std::uint8_t* codes, std::uint16_t* scales,
                         std::size_t rows, std::size_t cols,
                         WorkerPool* pool) noexcept {
    const std::size_t nb128 = cols / QK_PTQ1_0;
    (void) nb;
    auto run = [&](std::size_t r0, std::size_t r1, WorkerContext&) {
        std::int8_t c[QK_PTQ1_0];
        for (std::size_t r = r0; r < r1; ++r) {
            const BlockPTQ1_0* row = src + r * nb128;
            std::uint8_t*      dst = codes + r * nb128 * kTernaryPackedBlockBytes;
            std::uint16_t*     scl = scales + r * nb128;
            for (std::size_t b = 0; b < nb128; ++b) {
                decode_block_ptq1_ref(row[b], c);
                std::uint8_t* out = dst + b * kTernaryPackedBlockBytes;
                for (std::size_t j = 0; j < 32; ++j) {
                    // biased trit (0..2) of k = j, 32+j, 64+j, 96+j into the four 2-bit slots
                    const std::uint8_t t0 = static_cast<std::uint8_t>(c[j]      + 1);
                    const std::uint8_t t1 = static_cast<std::uint8_t>(c[32 + j] + 1);
                    const std::uint8_t t2 = static_cast<std::uint8_t>(c[64 + j] + 1);
                    const std::uint8_t t3 = static_cast<std::uint8_t>(c[96 + j] + 1);
                    out[j] = static_cast<std::uint8_t>(t0 | (t1 << 2) | (t2 << 4) | (t3 << 6));
                }
                scl[b] = row[b].d;
            }
        }
    };
    if (pool && pool->size() > 1) pool->parallel_for(rows, run);
    else { WorkerContext dummy{}; run(0, rows, dummy); }
}

void gemv_ternary_rows(const std::uint8_t* codes, const std::uint16_t* scales,
                       const ActQ8& acts, float* y, std::size_t row0, std::size_t row1,
                       std::size_t cols) noexcept {
    const std::size_t nb128 = cols / QK_PTQ1_0;
    if (nb128 > 64 || row0 >= row1) return;
    float bias[64];
    activation_bias(acts, nb128, bias);

    for (std::size_t r = row0; r < row1; ++r) {
        const std::uint8_t*  cbase = codes  + r * nb128 * kTernaryPackedBlockBytes;
        const std::uint16_t* sbase = scales + r * nb128;
        float sum;
#if NPU_ARCH_X64 && defined(__AVX2__)
        const __m256i mask03 = _mm256_set1_epi8(0x03);
        const __m256i ones   = _mm256_set1_epi16(1);
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        float  bias_sum = 0.0f;   // scalar: a per-lane bias would be counted once per lane

        // One 128-wide block: four unsigned code vectors x signed activations. The d_q8
        // scale of each sub-block is a load-broadcast straight from the block header, never a
        // computed float broadcast (that costs a store-forward stall and was worth ~3x).
        auto block = [&](const __m256i v, const __m256 dptv, const BlockQ8_0* ab) -> __m256 {
            __m256 f = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_and_si256(v, mask03),
                                         _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab[0].qs))), ones)),
                _mm256_broadcast_ss(&ab[0].scale));
            f = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(v, 2), mask03),
                                         _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab[1].qs))), ones)),
                _mm256_broadcast_ss(&ab[1].scale), f);
            f = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(v, 4), mask03),
                                         _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab[2].qs))), ones)),
                _mm256_broadcast_ss(&ab[2].scale), f);
            f = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(v, 6), mask03),
                                         _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab[3].qs))), ones)),
                _mm256_broadcast_ss(&ab[3].scale), f);
            return _mm256_mul_ps(f, dptv);          // one multiply by the block's fp16 scale
        };

        std::size_t b = 0;
        for (; b + 2 <= nb128; b += 2) {
            prefetch_t0(cbase + (b + 192) * kTernaryPackedBlockBytes);
            const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cbase + b * kTernaryPackedBlockBytes));
            const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cbase + (b + 1) * kTernaryPackedBlockBytes));
            const float d0 = f16_to_f32(sbase[b]);
            const float d1 = f16_to_f32(sbase[b + 1]);
            acc0 = _mm256_add_ps(acc0, block(v0, _mm256_set1_ps(d0), acts.blocks + b * 4));
            acc1 = _mm256_add_ps(acc1, block(v1, _mm256_set1_ps(d1), acts.blocks + (b + 1) * 4));
            bias_sum += d0 * bias[b] + d1 * bias[b + 1];
        }
        for (; b < nb128; ++b) {
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cbase + b * kTernaryPackedBlockBytes));
            const float d = f16_to_f32(sbase[b]);
            acc0 = _mm256_add_ps(acc0, block(v, _mm256_set1_ps(d), acts.blocks + b * 4));
            bias_sum += d * bias[b];
        }
        sum = hsum_f32(_mm256_add_ps(acc0, acc1)) - bias_sum;
#else
        std::int8_t c[QK_PTQ1_0];
        sum = 0.0f;
        for (std::size_t b = 0; b < nb128; ++b) {
            const std::uint8_t* cb = cbase + b * kTernaryPackedBlockBytes;
            for (std::size_t j = 0; j < 32; ++j)
                for (int s = 0; s < 4; ++s)
                    c[s * 32 + j] = static_cast<std::int8_t>(((cb[j] >> (2 * s)) & 3u) - 1u);
            const float dpt = f16_to_f32(sbase[b]);
            float blk = 0.0f;
            for (int s = 0; s < 4; ++s) {
                const BlockQ8_0& ab = acts.blocks[b * 4 + static_cast<std::size_t>(s)];
                std::int32_t d32 = 0;
                for (std::size_t i = 0; i < QK8_0; ++i)
                    d32 += static_cast<std::int32_t>(c[s * 32 + i]) * static_cast<std::int32_t>(ab.qs[i]);
                blk += ab.scale * static_cast<float>(d32);
            }
            sum += dpt * blk;
        }
#endif
        y[r] = sum;
    }
}

void gemv_ternary(const std::uint8_t* codes, const std::uint16_t* scales,
                  const ActQ8& acts, float* y,
                  std::size_t rows, std::size_t cols, WorkerPool* pool) noexcept {
    if (pool && pool->size() > 1) {
        pool->parallel_for(rows, [&](std::size_t r0, std::size_t r1, WorkerContext&) {
            gemv_ternary_rows(codes, scales, acts, y, r0, r1, cols);
        });
    } else {
        gemv_ternary_rows(codes, scales, acts, y, 0, rows, cols);
    }
}

void gemv_ternary_batch(const TernaryJob* jobs, std::size_t n_jobs, WorkerPool* pool) noexcept {
    if (!jobs || n_jobs == 0) return;
    std::size_t total = 0;
    for (std::size_t j = 0; j < n_jobs; ++j) total += jobs[j].rows;
    if (total == 0) return;

    // One dispatch for the whole batch: a worker walks the flat row space and every job it
    // touches runs inside the same parallel region, so a 151-matvec decode step pays one
    // dispatch, not 151.
    auto run = [&](std::size_t b0, std::size_t b1, WorkerContext&) {
        std::size_t base = 0;
        for (std::size_t j = 0; j < n_jobs; ++j) {
            const std::size_t r0 = base, r1 = base + jobs[j].rows;
            base = r1;
            if (r1 <= b0) continue;
            if (r0 >= b1) break;
            const std::size_t lo = r0 > b0 ? r0 : b0;
            const std::size_t hi = r1 < b1 ? r1 : b1;
            gemv_ternary_rows(jobs[j].codes, jobs[j].scales, *jobs[j].acts, jobs[j].y,
                                   lo - r0, hi - r0, jobs[j].cols);
        }
    };
    if (pool && pool->size() > 1) pool->parallel_for(total, run);
    else { WorkerContext dummy{}; run(0, total, dummy); }
}

namespace {

// Multi-token matvec: one weight read for NT tokens (NT a compile-time constant so the token
// loop unrolls and the accumulators stay in registers). This is what makes speculative
// decoding pay -- the sweep that produced one token now produces NT.
template <int NT>
void gemm_ternary_nt_rows(const std::uint8_t* codes, const std::uint16_t* scales,
                          const ActQ8* acts, float* y, std::size_t r0, std::size_t r1,
                          std::size_t y_stride, std::size_t cols) noexcept {
    const std::size_t nb128 = cols / QK_PTQ1_0;
    if (nb128 == 0 || nb128 > 64 || r0 >= r1) return;
    float bias[NT][64];
    for (int t = 0; t < NT; ++t) activation_bias(acts[t], nb128, bias[t]);

    for (std::size_t r = r0; r < r1; ++r) {
        const std::uint8_t*  cbase = codes  + r * nb128 * kTernaryPackedBlockBytes;
        const std::uint16_t* sbase = scales + r * nb128;
        float sums[NT];
#if NPU_ARCH_X64 && defined(__AVX2__)
        const __m256i mask03 = _mm256_set1_epi8(0x03);
        const __m256i ones   = _mm256_set1_epi16(1);
        __m256 acc[NT];
        float  bias_sum[NT];
        for (int t = 0; t < NT; ++t) { acc[t] = _mm256_setzero_ps(); bias_sum[t] = 0.0f; }

        for (std::size_t b = 0; b < nb128; ++b) {
            prefetch_t0(cbase + (b + 192) * kTernaryPackedBlockBytes);
            const __m256i v   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cbase + b * kTernaryPackedBlockBytes));
            const float   dpt = f16_to_f32(sbase[b]);
            const __m256  dv  = _mm256_set1_ps(dpt);
            __m256 f[NT];
            for (int t = 0; t < NT; ++t) f[t] = _mm256_setzero_ps();
            // The code vectors depend only on the weights: decode once, reuse for every token.
            for (int s = 0; s < 4; ++s) {
                const __m256i c = _mm256_and_si256(_mm256_srli_epi16(v, 2 * s), mask03);
                for (int t = 0; t < NT; ++t) {
                    const BlockQ8_0& ab = acts[t].blocks[b * 4 + static_cast<std::size_t>(s)];
                    const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab.qs));
                    const __m256i q = _mm256_madd_epi16(_mm256_maddubs_epi16(c, a), ones);
                    f[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q), _mm256_broadcast_ss(&ab.scale), f[t]);
                }
            }
            for (int t = 0; t < NT; ++t) {
                acc[t] = _mm256_add_ps(acc[t], _mm256_mul_ps(f[t], dv));
                bias_sum[t] += dpt * bias[t][b];
            }
        }
        for (int t = 0; t < NT; ++t) sums[t] = hsum_f32(acc[t]) - bias_sum[t];
#else
        std::int8_t c[QK_PTQ1_0];
        for (int t = 0; t < NT; ++t) sums[t] = 0.0f;
        for (std::size_t b = 0; b < nb128; ++b) {
            const std::uint8_t* cb = cbase + b * kTernaryPackedBlockBytes;
            for (std::size_t j = 0; j < 32; ++j)
                for (int s = 0; s < 4; ++s)
                    c[s * 32 + j] = static_cast<std::int8_t>(((cb[j] >> (2 * s)) & 3u) - 1u);
            const float dpt = f16_to_f32(sbase[b]);
            for (int t = 0; t < NT; ++t) {
                float blk = 0.0f;
                for (int s = 0; s < 4; ++s) {
                    const BlockQ8_0& ab = acts[t].blocks[b * 4 + static_cast<std::size_t>(s)];
                    std::int32_t d32 = 0;
                    for (std::size_t i = 0; i < QK8_0; ++i)
                        d32 += static_cast<std::int32_t>(c[s * 32 + i]) * static_cast<std::int32_t>(ab.qs[i]);
                    blk += ab.scale * static_cast<float>(d32);
                }
                sums[t] += dpt * blk;
            }
        }
#endif
        for (int t = 0; t < NT; ++t) y[static_cast<std::size_t>(t) * y_stride + r] = sums[t];
    }
}

template <int NT>
void dispatch_nt(const std::uint8_t* codes, const std::uint16_t* scales, const ActQ8* acts,
                 float* y, std::size_t rows, std::size_t cols, WorkerPool* pool) noexcept {
    if (pool && pool->size() > 1) {
        pool->parallel_for(rows, [&](std::size_t r0, std::size_t r1, WorkerContext&) {
            gemm_ternary_nt_rows<NT>(codes, scales, acts, y, r0, r1, rows, cols);
        });
    } else {
        gemm_ternary_nt_rows<NT>(codes, scales, acts, y, 0, rows, rows, cols);
    }
}

} // namespace

void gemm_ternary(const std::uint8_t* codes, const std::uint16_t* scales,
                  const ActQ8* acts, float* y, std::size_t rows, std::size_t cols,
                  std::size_t n_tokens, WorkerPool* pool) noexcept {
    if (n_tokens == 0 || !acts || !y) return;
    if (n_tokens == 1) { gemv_ternary(codes, scales, acts[0], y, rows, cols, pool); return; }

    // More tokens than the register budget: they run as consecutive chunks of kMTokens, and
    // y for chunk `base` starts at y + base * rows.
    for (std::size_t base = 0; base < n_tokens; base += kMTokens) {
        const std::size_t nt = (n_tokens - base < kMTokens) ? (n_tokens - base) : kMTokens;
        const ActQ8* a  = acts + base;
        float* const yc = y + base * rows;
        switch (nt) {
            case 2: dispatch_nt<2>(codes, scales, a, yc, rows, cols, pool); break;
            case 3: dispatch_nt<3>(codes, scales, a, yc, rows, cols, pool); break;
            case 4: dispatch_nt<4>(codes, scales, a, yc, rows, cols, pool); break;
            case 5: dispatch_nt<5>(codes, scales, a, yc, rows, cols, pool); break;
            case 6: dispatch_nt<6>(codes, scales, a, yc, rows, cols, pool); break;
            case 7: dispatch_nt<7>(codes, scales, a, yc, rows, cols, pool); break;
            case 8: dispatch_nt<8>(codes, scales, a, yc, rows, cols, pool); break;
            default: gemv_ternary(codes, scales, a[0], yc, rows, cols, pool); break;
        }
    }
}

void gemv_ternary_ref(const BlockPTQ1_0* W, const float* x, float* y,
                      std::size_t rows, std::size_t cols) noexcept {
    const std::size_t nb128 = cols / QK_PTQ1_0;
    std::int8_t c[QK_PTQ1_0];
    for (std::size_t r = 0; r < rows; ++r) {
        float acc = 0.0f;
        for (std::size_t b = 0; b < nb128; ++b) {
            const BlockPTQ1_0& blk = W[r * nb128 + b];
            decode_block_ptq1_ref(blk, c);
            const float d = f16_to_f32(blk.d);
            float dot = 0.0f;
            for (std::size_t i = 0; i < QK_PTQ1_0; ++i) dot += static_cast<float>(c[i]) * x[b * QK_PTQ1_0 + i];
            acc += d * dot;
        }
        y[r] = acc;
    }
}


// =============================================================================================
// Per-128 activation layout: one convert per ternary block, and vpdpbusd where the CPU has it.
//
// Two kernel bodies over the same data, chosen once at load time (Veltra's NB_MODE 0/1 idea):
//   fold   vpmaddubsw + vpmaddwd, four planes summed in int32, one convert      (every x86-64 AVX2)
//   vnni   vpdpbusd, four planes accumulated in one integer register            (Zen 4/5, ICL+)
// Zen 3 has neither AVX512-VNNI nor AVX-VNNI, so it takes `fold`; that is the whole answer to
// "can the NPU use DP4A" on a Zen 3 machine: no, the instruction does not exist there.
// =============================================================================================
#if defined(__GNUC__) && !defined(_MSC_VER)
#define NPU_TARGET_VNNI_ATTR __attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
#define NPU_VNNI_BODY 1
#else
#define NPU_TARGET_VNNI_ATTR
#define NPU_VNNI_BODY 0
#endif

void quantize_acts128(const float* x, Act128* out, std::size_t cols) noexcept {
    const std::size_t nb = cols / QK_PTQ1_0;
    for (std::size_t b = 0; b < nb; ++b) {
        const float* src = x + b * QK_PTQ1_0;
        float amax = 0.0f;
        for (std::size_t i = 0; i < QK_PTQ1_0; ++i) amax = std::max(amax, std::fabs(src[i]));
        const float scale = amax > 0.0f ? amax / 127.0f : 0.0f;
        const float inv   = scale > 0.0f ? 1.0f / scale : 0.0f;
        BlockQ8_0 tmp[QK_PTQ1_0 / 32];
        quantize_q8_0(src, tmp, QK_PTQ1_0);          // reuse the Q8 quantiser's rounding
        std::int32_t sum = 0;
        for (std::size_t s = 0; s < 4; ++s)
            for (std::size_t j = 0; j < 32; ++j) {
                int q = static_cast<int>(std::lrint(src[s * 32 + j] * inv));
                q = std::max(-127, std::min(127, q));
                out[b].q[s * 32 + j] = static_cast<std::int8_t>(q);
                sum += q;
            }
        out[b].scale = scale;
        out[b].sum   = sum;
    }
}

namespace {

// The {+1} bias is removed from the summed lanes, never per lane: each int32 lane holds 1/8 of the
// dot product, so subtracting the act sum in every lane would cost eight times too much.
//
// Written as a macro rather than a shared lambda because the two bodies must be compiled under
// different -mattr sets: sharing one instantiation would leave AVX-512 instructions in the path a
// Zen 3 CPU also takes.
#define NPU_ACT128_ROW_LOOP(DOT)                                                               \
    const __m256i m03 = _mm256_set1_epi8(0x03);                                                \
    for (std::size_t r = row0; r < row1; ++r) {                                                \
        const std::uint8_t*  cb = codes  + r * nb * kTernaryPackedBlockBytes;                   \
        const std::uint16_t* sb = scales + r * nb;                                             \
        __m256 acc[NT];                                                                        \
        float  bias[NT];                                                                       \
        for (std::size_t t = 0; t < NT; ++t) { acc[t] = _mm256_setzero_ps(); bias[t] = 0.0f; }  \
        for (std::size_t b = 0; b < nb; ++b) {                                                 \
            prefetch_t0(cb + (b + 192) * kTernaryPackedBlockBytes);                             \
            const __m256i v  = _mm256_loadu_si256(                                             \
                reinterpret_cast<const __m256i*>(cb + b * kTernaryPackedBlockBytes));           \
            const __m256i p0 = _mm256_and_si256(v, m03);                                        \
            const __m256i p1 = _mm256_and_si256(_mm256_srli_epi16(v, 2), m03);                  \
            const __m256i p2 = _mm256_and_si256(_mm256_srli_epi16(v, 4), m03);                  \
            const __m256i p3 = _mm256_and_si256(_mm256_srli_epi16(v, 6), m03);                  \
            const float dpt = f16_to_f32(sb[b]);                                                \
            for (std::size_t t = 0; t < NT; ++t) {                                             \
                const Act128& a = acts[t * astride + b];                                             \
                const __m256i i = (DOT)(p0, p1, p2, p3, a);                                     \
                const float d = dpt * a.scale;                                                  \
                acc[t]  = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i), _mm256_broadcast_ss(&d), acc[t]); \
                bias[t] += d * static_cast<float>(a.sum);                                        \
            }                                                                                   \
        }                                                                                       \
        for (std::size_t t = 0; t < NT; ++t)                                                    \
            y[t * y_stride + r] = hsum_f32(acc[t]) - bias[t];                                    \
    }

// AVX2: four planes, four maddubs/madd pairs, one int32 sum (every x86-64 with AVX2)
inline __m256i fold_planes(const __m256i p0, const __m256i p1, const __m256i p2, const __m256i p3,
                           const Act128& a) noexcept {
    const __m256i ones = _mm256_set1_epi16(1);
    auto m = [&](const __m256i p, int s) {
        return _mm256_madd_epi16(_mm256_maddubs_epi16(
                   p, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a.q + 32 * s))), ones);
    };
    return _mm256_add_epi32(_mm256_add_epi32(m(p0, 0), m(p1, 1)),
                            _mm256_add_epi32(m(p2, 2), m(p3, 3)));
}

#if NPU_VNNI_BODY
// DP4A: four planes, four vpdpbusd into ONE integer register (Zen 4/5, Ice Lake+)
inline __m256i vnni_planes(const __m256i p0, const __m256i p1, const __m256i p2, const __m256i p3,
                           const Act128& a) noexcept {
    __m256i acc = _mm256_setzero_si256();
    acc = _mm256_dpbusd_epi32(acc, p0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a.q)));
    acc = _mm256_dpbusd_epi32(acc, p1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a.q + 32)));
    acc = _mm256_dpbusd_epi32(acc, p2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a.q + 64)));
    acc = _mm256_dpbusd_epi32(acc, p3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a.q + 96)));
    return acc;
}

template <std::size_t NT>
NPU_TARGET_VNNI_ATTR void gemm_act128_vnni(const std::uint8_t* codes, const std::uint16_t* scales,
                                           const Act128* acts, float* y, std::size_t y_stride,
                                           std::size_t row0, std::size_t row1, std::size_t cols,
                                           std::size_t astride) noexcept {
    const std::size_t nb = cols / QK_PTQ1_0;
    auto dot = [](const __m256i p0, const __m256i p1, const __m256i p2, const __m256i p3,
                  const Act128& a) { return vnni_planes(p0, p1, p2, p3, a); };
    NPU_ACT128_ROW_LOOP(dot)
}
#endif

template <std::size_t NT>
void gemm_act128_fold(const std::uint8_t* codes, const std::uint16_t* scales,
                      const Act128* acts, float* y, std::size_t y_stride,
                      std::size_t row0, std::size_t row1, std::size_t cols,
                      std::size_t astride) noexcept {
    const std::size_t nb = cols / QK_PTQ1_0;
    NPU_ACT128_ROW_LOOP(fold_planes)
}

template <class Body>
void dispatch_rows(Body&& body, std::size_t rows, WorkerPool* pool) noexcept {
    if (pool && pool->size() > 1) {
        pool->parallel_for(rows, [&](std::size_t r0, std::size_t r1, WorkerContext&) {
            body(r0, r1);
        });
    } else {
        body(0, rows);
    }
}

#undef NPU_ACT128_ROW_LOOP

} // namespace

const char* ternary_act128_isa() noexcept {
#if NPU_VNNI_BODY
    const CpuCaps& c = cpu_caps();
    if (c.avx512_vnni && c.avx512vl && !getenv("NPU_ISA_AVX2")) return "vpdpbusd";
#endif
    return "vpmaddubsw";
}

void gemm_ternary_act128(const std::uint8_t* codes, const std::uint16_t* scales,
                         const Act128* acts, float* y, std::size_t rows, std::size_t cols,
                         std::size_t n_tokens, WorkerPool* pool, std::size_t act_stride) noexcept {
    if (rows == 0 || n_tokens == 0) return;
    const std::size_t astride = act_stride ? act_stride : cols / QK_PTQ1_0;
    const bool vnni = ternary_act128_isa()[0] == 'v';

    // More than one tile of tokens is a prompt (prefill). It runs as ceil(M/8) full weight passes,
    // NOT as one pass with the token tiles inside the row loop. That was implemented and measured
    // both ways on a 2B model (npu_prefill_bench): the row-outer version keeps the weights in L1
    // but re-reads the M-token activation band once per row, and that band is M x nb x 160 bytes --
    // at M=512 it is 60x the weight bytes per row, so pp512 came out 1.86x slower. Chunking keeps
    // the 8-token band L2-resident and holds a flat ~73 tok/s from M=32 to M=512.
    for (std::size_t m0 = 0; m0 < n_tokens; m0 += kMTokens) {
        const std::size_t mt = std::min(kMTokens, n_tokens - m0);
        const Act128* at = acts + m0 * astride;
        float* yt = y + m0 * rows;
        auto run = [&](std::size_t r0, std::size_t r1) {
#if NPU_VNNI_BODY
            if (vnni) {
                switch (mt) {
#define NPU_VNNI_CASE(N) case N: gemm_act128_vnni<N>(codes, scales, at, yt, rows, r0, r1, cols, astride); break;
                    NPU_VNNI_CASE(1) NPU_VNNI_CASE(2) NPU_VNNI_CASE(3) NPU_VNNI_CASE(4)
                    NPU_VNNI_CASE(5) NPU_VNNI_CASE(6) NPU_VNNI_CASE(7) NPU_VNNI_CASE(8)
#undef NPU_VNNI_CASE
                    default: break;
                }
                return;
            }
#endif
            switch (mt) {
#define NPU_FOLD_CASE(N) case N: gemm_act128_fold<N>(codes, scales, at, yt, rows, r0, r1, cols, astride); break;
                NPU_FOLD_CASE(1) NPU_FOLD_CASE(2) NPU_FOLD_CASE(3) NPU_FOLD_CASE(4)
                NPU_FOLD_CASE(5) NPU_FOLD_CASE(6) NPU_FOLD_CASE(7) NPU_FOLD_CASE(8)
#undef NPU_FOLD_CASE
                default: break;
            }
        };
        dispatch_rows(run, rows, pool);
    }
}

} // namespace npu
