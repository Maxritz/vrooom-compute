#include "npu_head.hpp"
#include "npu_kernels.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <vector>

namespace npu {
namespace {

using Clock = std::chrono::steady_clock;

inline float f16_to_f32h(std::uint16_t h) noexcept {
#if NPU_ARCH_X64 && (defined(__F16C__) || defined(_MSC_VER))
    return _cvtsh_ss(h);
#else
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    std::uint32_t exp  = (h >> 10) & 0x1Fu;
    std::uint32_t mant = h & 0x3FFu;
    std::uint32_t bits;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            exp = 127 - 15 + 1;
            while ((mant & 0x400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x3FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) bits = sign | 0x7F800000u | (mant << 13);
    else bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    float f; std::memcpy(&f, &bits, sizeof(f)); return f;
#endif
}

// Partial dot of one row over a strided set of 128-wide blocks. With step == 1 and b0 == 0 this
// is the exact row product; with a larger step it is the level-1 preview.
float row_dot_strided(const std::uint8_t* codes_row, const std::uint16_t* scales_row,
                      const BlockQ8_0* acts_blocks, std::size_t nb128,
                      std::size_t step, std::size_t b0) noexcept {
    float sum = 0.0f;
#if NPU_ARCH_X64 && defined(__AVX2__)
    const __m256i mask03 = _mm256_set1_epi8(0x03);
    const __m256i ones   = _mm256_set1_epi16(1);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    bool alt = false;
    for (std::size_t b = b0; b < nb128; b += step) {
        const __m256i v   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(codes_row + b * kTernaryPackedBlockBytes));
        const __m256  dv  = _mm256_set1_ps(f16_to_f32h(scales_row[b]));
        __m256 f = _mm256_setzero_ps();
        for (int s = 0; s < 4; ++s) {
            const BlockQ8_0& ab = acts_blocks[b * 4 + static_cast<std::size_t>(s)];
            const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab.qs));
            const __m256i c = _mm256_and_si256(_mm256_srli_epi16(v, 2 * s), mask03);
            const __m256i q = _mm256_madd_epi16(_mm256_maddubs_epi16(c, a), ones);
            f = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q), _mm256_broadcast_ss(&ab.scale), f);
        }
        const __m256 t = _mm256_mul_ps(f, dv);
        if (alt) acc1 = _mm256_add_ps(acc1, t);
        else     acc0 = _mm256_add_ps(acc0, t);
        alt = !alt;
    }
    const __m256 acc = _mm256_add_ps(acc0, acc1);
    const __m128 hi = _mm256_extractf128_ps(acc, 1);
    const __m128 lo = _mm256_castps256_ps128(acc);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehdup_ps(s));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    sum = _mm_cvtss_f32(s);
#else
    for (std::size_t b = b0; b < nb128; b += step) {
        const std::uint8_t* cb = codes_row + b * kTernaryPackedBlockBytes;
        const float dpt = f16_to_f32h(scales_row[b]);
        float blk = 0.0f;
        for (int s = 0; s < 4; ++s) {
            const BlockQ8_0& ab = acts_blocks[b * 4 + static_cast<std::size_t>(s)];
            std::int32_t d32 = 0;
            for (std::size_t j = 0; j < 32; ++j) {
                const std::int32_t code = static_cast<std::int32_t>(((cb[j] >> (2 * s)) & 3u) - 1u);
                d32 += code * static_cast<std::int32_t>(ab.qs[j]);
            }
            blk += ab.scale * static_cast<float>(d32);
        }
        sum += dpt * blk;
    }
#endif
    return sum;
}

// the {+1} bias of the packed codes, over the same strided block set
float row_bias_strided(const std::uint16_t* scales_row, const BlockQ8_0* acts_blocks,
                       const ActQ8& acts, std::size_t nb128, std::size_t step, std::size_t b0) noexcept {
    float s = 0.0f;
    for (std::size_t b = b0; b < nb128; b += step) {
        float inner = 0.0f;
        for (int q = 0; q < 4; ++q) {
            const std::size_t k = b * 4 + static_cast<std::size_t>(q);
            inner += acts_blocks[k].scale * static_cast<float>(acts.sums[k]);
        }
        s += f16_to_f32h(scales_row[b]) * inner;
    }
    return s;
}

// one 128-wide block of one row: exact partial dot, no bias correction
inline float row_dot_blocks(const std::uint8_t* codes_row, const BlockQ8_0* acts_blocks,
                            std::size_t b) noexcept {
    float sum = 0.0f;
#if NPU_ARCH_X64 && defined(__AVX2__)
    const __m256i mask03 = _mm256_set1_epi8(0x03);
    const __m256i ones   = _mm256_set1_epi16(1);
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(codes_row + b * kTernaryPackedBlockBytes));
    __m256 f = _mm256_setzero_ps();
    for (int s = 0; s < 4; ++s) {
        const BlockQ8_0& ab = acts_blocks[b * 4 + static_cast<std::size_t>(s)];
        const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab.qs));
        const __m256i c = _mm256_and_si256(_mm256_srli_epi16(v, 2 * s), mask03);
        const __m256i q = _mm256_madd_epi16(_mm256_maddubs_epi16(c, a), ones);
        f = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q), _mm256_broadcast_ss(&ab.scale), f);
    }
    const __m128 hi = _mm256_extractf128_ps(f, 1);
    const __m128 l  = _mm256_castps256_ps128(f);
    __m128 t = _mm_add_ps(l, hi);
    t = _mm_add_ps(t, _mm_movehdup_ps(t));
    t = _mm_add_ps(t, _mm_movehl_ps(t, t));
    sum = _mm_cvtss_f32(t);
#else
    const std::uint8_t* cb = codes_row + b * kTernaryPackedBlockBytes;
    for (int s = 0; s < 4; ++s) {
        const BlockQ8_0& ab = acts_blocks[b * 4 + static_cast<std::size_t>(s)];
        std::int32_t d32 = 0;
        for (std::size_t j = 0; j < 32; ++j) {
            const std::int32_t code = static_cast<std::int32_t>(((cb[j] >> (2 * s)) & 3u) - 1u);
            d32 += code * static_cast<std::int32_t>(ab.qs[j]);
        }
        sum += ab.scale * static_cast<float>(d32);
    }
#endif
    return sum;
}

} // namespace

void lm_head_full(const std::uint8_t* codes, const std::uint16_t* scales, const ActQ8& acts,
                  float* logits, std::size_t rows, std::size_t cols, WorkerPool* pool) noexcept {
    gemv_ternary(codes, scales, acts, logits, rows, cols, pool);
}

LmHeadResult lm_head_screened(const std::uint8_t* codes, const std::uint16_t* scales,
                              const ActQ8& acts, float* logits, std::size_t rows, std::size_t cols,
                              const HeadScreenConfig& cfg, float* scratch,
                              WorkerPool* pool) noexcept {
    LmHeadResult res;
    const std::size_t nb128 = cols / QK_PTQ1_0;
    const std::size_t row_bytes = nb128 * kTernaryPackedBlockBytes + nb128 * sizeof(std::uint16_t);
    const std::size_t step  = cfg.preview_step ? cfg.preview_step : 1;
    const std::size_t k = std::min(cfg.shortlist ? cfg.shortlist : rows, rows);
    res.bytes_full = rows * row_bytes;

    if (step == 1 || k >= rows) {           // nothing screened: just be exact
        lm_head_full(codes, scales, acts, logits, rows, cols, pool);
        res.bytes_read = res.bytes_full;
        res.shortlisted = rows;
        return res;
    }

    // The bias term of the packed codes does not depend on the row's codes, only on its scales,
    // so the per-activation-block part is computed once instead of once per row.
    std::vector<float> inner(nb128 * 4);
    for (std::size_t b = 0; b < nb128; ++b) {
        for (int q = 0; q < 4; ++q) {
            const std::size_t i = b * 4 + static_cast<std::size_t>(q);
            inner[i] = acts.blocks[i].scale * static_cast<float>(acts.sums[i]);
        }
    }

    // ---- level 1: strided preview for every row
    auto coarse = [&](std::size_t r0, std::size_t r1, WorkerContext&) {
        for (std::size_t r = r0; r < r1; ++r) {
            const std::uint8_t*  c = codes  + r * nb128 * kTernaryPackedBlockBytes;
            const std::uint16_t* s = scales + r * nb128;
            float acc = 0.0f;
            const std::size_t b0 = 0;
            const std::size_t b1 = cfg.preview_contiguous
                                     ? std::max<std::size_t>((nb128 + step - 1) / step, 1)
                                     : nb128;
            const std::size_t bs = cfg.preview_contiguous ? 1 : step;
            for (std::size_t b = b0; b < b1; b += bs) {
                const float dpt = f16_to_f32h(s[b]);
                acc += dpt * (row_dot_blocks(c, acts.blocks, b) - inner[b * 4] - inner[b * 4 + 1]
                              - inner[b * 4 + 2] - inner[b * 4 + 3]);
            }
            scratch[r] = acc;
        }
    };
    const Clock::time_point tp1 = Clock::now();
    if (pool && pool->size() > 1) pool->parallel_for(rows, coarse);
    else { WorkerContext d{}; coarse(0, rows, d); }
    res.coarse_ms = std::chrono::duration<double, std::milli>(Clock::now() - tp1).count();
    res.bytes_read += rows * ((nb128 + step - 1) / step) * kTernaryPackedBlockBytes;

    // ---- selection without sorting 250k rows: a histogram over the coarse scores.
    // Two passes over a 1 MiB array instead of an O(n log n) partial sort (which measured 2.2 ms
    // here, i.e. more than the bytes we had just saved).
    float lo = scratch[0], hi = scratch[0];
    for (std::size_t r = 1; r < rows; ++r) {
        lo = std::min(lo, scratch[r]);
        hi = std::max(hi, scratch[r]);
    }
    if (!(hi > lo)) {                        // degenerate scores: fall back to exact
        lm_head_full(codes, scales, acts, logits, rows, cols, pool);
        res.bytes_read = res.bytes_full;
        res.shortlisted = rows;
        return res;
    }
    constexpr std::size_t kBins = 1024;
    std::vector<std::uint32_t> hist(kBins, 0);
    const float scale_bin = static_cast<float>(kBins) / (hi - lo);
    for (std::size_t r = 0; r < rows; ++r) {
        std::size_t bin = static_cast<std::size_t>((scratch[r] - lo) * scale_bin);
        if (bin >= kBins) bin = kBins - 1;
        ++hist[bin];
    }
    std::size_t cum = 0, cut_bin = kBins - 1;
    for (std::size_t b = kBins; b-- > 0;) {
        cum += hist[b];
        if (cum >= k) { cut_bin = b; break; }
    }
    const float thresh = lo + static_cast<float>(cut_bin) / scale_bin;
    // thread-local so a decode step does not pay an allocation per call
    static thread_local std::vector<std::uint32_t> idx_holder;
    std::vector<std::uint32_t>& idx = idx_holder;
    idx.clear();
    idx.reserve(k + 64);
    for (std::size_t r = 0; r < rows && idx.size() < k + 64; ++r)
        if (scratch[r] >= thresh) idx.push_back(static_cast<std::uint32_t>(r));
    if (idx.size() > k) {
        std::partial_sort(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(k), idx.end(),
                          [&](std::uint32_t a, std::uint32_t b) { return scratch[a] > scratch[b]; });
        idx.resize(k);
    }
    res.shortlisted = idx.size();

    if (cfg.keep_coarse) std::memcpy(logits, scratch, rows * sizeof(float));
    else std::fill(logits, logits + rows, -std::numeric_limits<float>::infinity());

    // ---- level 2: exact dot for the shortlist only
    auto fine = [&](std::size_t i0, std::size_t i1, WorkerContext&) {
        for (std::size_t i = i0; i < i1; ++i) {
            const std::size_t r = idx[i];
            const std::uint8_t*  c = codes  + r * nb128 * kTernaryPackedBlockBytes;
            const std::uint16_t* s = scales + r * nb128;
            logits[r] = row_dot_strided(c, s, acts.blocks, nb128, 1, 0)
                      - row_bias_strided(s, acts.blocks, acts, nb128, 1, 0);
        }
    };
    const Clock::time_point tp2 = Clock::now();
    if (pool && pool->size() > 1) pool->parallel_for(idx.size(), fine);
    else { WorkerContext d{}; fine(0, idx.size(), d); }
    res.fine_ms = std::chrono::duration<double, std::milli>(Clock::now() - tp2).count();

    res.bytes_read += idx.size() * row_bytes;
    return res;
}


} // namespace npu
