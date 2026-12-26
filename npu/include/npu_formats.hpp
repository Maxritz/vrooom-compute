#pragma once
// Native block-scaled weight formats in the device datapath.
//
// The engine this device serves (openset-llm) ships integer kernels, not f32 ones: `ptq1-*` for
// ternary in 16-row panels, and `x1-q4k` for Q4_K, whose own comment describes the shape --
// "integer sub-block scales/mins (vpmulld), and one float flush per 256-weight super-block. Same
// q4_K / q8_K integer math as ggml's vec_dot_q4_K_q8_K".
//
// That is the arrangement worth copying, and it is the same one block-scaled FP4 has on a Blackwell
// tensor core: the quantised block structure is *native machine state*. The payload stays packed,
// accumulation is integer, and the scale is applied once per block at the end. Nothing is
// dequantised to f32 on the way in -- a format is a property of the datapath, not a preprocessing
// step. This header gives the device that structure for the formats our files actually use:
//
//   PTQ1_0   1.75 bpw   trits, one fp16 scale per 128      (the shipping path, npu_ternary.hpp)
//   Q8_0     8.50 bpw   int8, one fp16 scale per 32
//   Q4_K     ~4.50 bpw  4-bit, 6-bit sub-block scale+min, fp16 per-256 super-block d/dmin
//
// Each kernel here is integer-accumulate with a per-block flush, so the same device serves whatever
// format the engine's model is in instead of demanding one.

#include "npu_gguf.hpp"
#include "npu_kernels.hpp"
#include "npu_ternary.hpp"

#include <cstdint>
#include <cstring>
#include <vector>

namespace npu {

enum class WeightFormat { IQ4_XS, Unknown, PTQ1_0, Q8_0, Q4_K };

struct FormatInfo {
    const char* name;
    std::size_t elems;    // weights per block
    std::size_t bytes;    // bytes per block, including the scale(s)
    double bpw;
};

inline FormatInfo format_info(WeightFormat f) noexcept {
    switch (f) {
        case WeightFormat::PTQ1_0: return {"ptq1_0", 128, 28, 1.75};
        case WeightFormat::Q8_0:   return {"q8_0", 32, 34, 8.50};
        case WeightFormat::Q4_K:   return {"q4_k", 256, 144, 4.50};
        case WeightFormat::IQ4_XS: return {"iq4_xs", 256, 136, 4.25};
        default:                   return {"unknown", 0, 0, 0.0};
    }
}

inline WeightFormat weight_format_of(GGMLType t) noexcept {
    switch (t) {
        case GGMLType::PTQ1_0: return WeightFormat::PTQ1_0;
        case GGMLType::Q8_0:   return WeightFormat::Q8_0;
        case GGMLType::Q4_K:   return WeightFormat::Q4_K;
        case GGMLType::IQ4_XS: return WeightFormat::IQ4_XS;
        default:               return WeightFormat::Unknown;
    }
}

// IQ4_XS is sized and dispatched but not decoded yet: there is no file in this sandbox to check a
// decode against, and an unvalidated decoder is worse than a refusal. Keep the two questions apart.
inline bool format_supported(WeightFormat f) noexcept { return f != WeightFormat::Unknown; }
inline bool format_decodable(WeightFormat f) noexcept {
    return f == WeightFormat::PTQ1_0 || f == WeightFormat::Q8_0 || f == WeightFormat::Q4_K;
}

// ---- fp16 helpers (scales arrive as ggml_half in every block format)
inline float f16_to_f32(std::uint16_t h) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    const std::uint32_t exp = (h >> 10) & 0x1Fu;
    const std::uint32_t mant = h & 0x3FFu;
    std::uint32_t bits;
    if (exp == 0) bits = sign;                                   // zero/denormal -> zero
    else if (exp == 31) bits = sign | 0x7F800000u;
    else bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// ggml's get_scale_min_k4: 8 sub-blocks of 6-bit scale and 6-bit min, packed into 12 bytes.
inline void q4k_scale_min(int j, const std::uint8_t* q, std::uint8_t* d, std::uint8_t* m) noexcept {
    if (j < 4) {
        *d = q[j] & 63u;
        *m = q[j + 4] & 63u;
    } else {
        *d = static_cast<std::uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        *m = static_cast<std::uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

#if defined(__AVX2__)
// cvtepi8_epi16 widens only 16 bytes, so a 32-wide dot needs both halves explicitly.
inline std::int32_t dot_i8_32(const std::int8_t* a, const std::int8_t* b) noexcept {
    const __m128i al = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a));
    const __m128i ah = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + 16));
    const __m128i bl = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b));
    const __m128i bh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + 16));
    const __m256i p = _mm256_add_epi32(
        _mm256_madd_epi16(_mm256_cvtepi8_epi16(al), _mm256_cvtepi8_epi16(bl)),
        _mm256_madd_epi16(_mm256_cvtepi8_epi16(ah), _mm256_cvtepi8_epi16(bh)));
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

// 32 unsigned 4-bit weights against 32 signed int8 activations, integer end to end
inline std::int32_t dot_u4_i8_32(const std::uint8_t* nib, const std::int8_t* b) noexcept {
    const __m128i wl = _mm_loadu_si128(reinterpret_cast<const __m128i*>(nib));
    const __m128i wh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(nib + 16));
    const __m128i bl = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b));
    const __m128i bh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + 16));
    const __m256i p = _mm256_add_epi32(
        _mm256_madd_epi16(_mm256_cvtepu8_epi16(wl), _mm256_cvtepi8_epi16(bl)),
        _mm256_madd_epi16(_mm256_cvtepu8_epi16(wh), _mm256_cvtepi8_epi16(bh)));
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}
#else
inline std::int32_t dot_i8_32(const std::int8_t* a, const std::int8_t* b) noexcept {
    std::int32_t s = 0;
    for (int i = 0; i < 32; ++i) s += static_cast<std::int32_t>(a[i]) * b[i];
    return s;
}
inline std::int32_t dot_u4_i8_32(const std::uint8_t* nib, const std::int8_t* b) noexcept {
    std::int32_t s = 0;
    for (int i = 0; i < 32; ++i) s += static_cast<std::int32_t>(nib[i]) * b[i];
    return s;
}
#endif

// ---- Q8_0: int8 payload, one fp16 scale per 32. w_i = d * q_i.
inline float dot_q8_0_row(const std::uint8_t* row, const BlockQ8_0* acts, std::size_t nb) noexcept {
    float acc = 0.0f;
    for (std::size_t b = 0; b < nb; ++b) {
        std::uint16_t dh;
        std::memcpy(&dh, row + b * 34, 2);
        const std::int8_t* w = reinterpret_cast<const std::int8_t*>(row + b * 34 + 2);
        const std::int32_t isum = dot_i8_32(w, acts[b].qs);
        acc += f16_to_f32(dh) * acts[b].scale * static_cast<float>(isum);   // integer dot, one flush
    }
    return acc;
}

// ---- Q4_K: 256-weight super-block {fp16 d, fp16 dmin, 12 B packed 6-bit sc/m, 128 B nibbles}.
// w = d * sc * q - dmin * m, so per 32-block: d_a * (d * sc * isum - dmin * m * bsum).
inline float dot_q4_k_row(const std::uint8_t* row, const BlockQ8_0* acts,
                          const std::int32_t* asums, std::size_t cols) noexcept {
    const std::size_t nsb = cols / 256;
    float acc = 0.0f;
    for (std::size_t s = 0; s < nsb; ++s) {
        const std::uint8_t* blk = row + s * 144;
        std::uint16_t dh, dmh;
        std::memcpy(&dh, blk, 2);
        std::memcpy(&dmh, blk + 2, 2);
        const float d = f16_to_f32(dh);
        const float dmin = f16_to_f32(dmh);
        const std::uint8_t* scales = blk + 4;
        const std::uint8_t* qs = blk + 16;

        for (int j = 0; j < 8; ++j) {
            std::uint8_t sc, m;
            q4k_scale_min(j, scales, &sc, &m);
            // weights [j*32, j*32+32) are the low nibbles of group j/2, or the high nibbles
            const std::uint8_t* half = qs + (j / 2) * 32;
            std::uint8_t nib[32];
            if ((j & 1) == 0)
                for (int i = 0; i < 32; ++i) nib[i] = half[i] & 0x0Fu;
            else
                for (int i = 0; i < 32; ++i) nib[i] = half[i] >> 4;

            const std::size_t ab = s * 8 + static_cast<std::size_t>(j);
            const std::int32_t isum = dot_u4_i8_32(nib, acts[ab].qs);
            const std::int32_t bsum = asums[ab];                 // sum of the activation bytes
            const float block = d * static_cast<float>(sc) * static_cast<float>(isum) -
                                dmin * static_cast<float>(m) * static_cast<float>(bsum);
            acc += acts[ab].scale * block;
        }
    }
    return acc;
}

// One row of any supported format against quantised activations.
inline float dot_row(WeightFormat f, const std::uint8_t* row, const BlockQ8_0* acts,
                     const std::int32_t* asums, std::size_t cols) noexcept {
    switch (f) {
        case WeightFormat::Q8_0: return dot_q8_0_row(row, acts, cols / 32);
        case WeightFormat::Q4_K: return dot_q4_k_row(row, acts, asums, cols);
        default:                 return 0.0f;
    }
}

inline std::size_t format_row_bytes(WeightFormat f, std::size_t cols) noexcept {
    const FormatInfo fi = format_info(f);
    return fi.elems ? (cols / fi.elems) * fi.bytes : 0;
}

// y[t*rows + r] = W[r] . x_t for nt tokens. The weight bytes are loaded once per block and applied
// to every token, which is the property that makes prefill cheaper per token than decode; a real
// panel kernel (npu_ternary's, or the engine's 16-row layout) does the same thing at larger width.
inline void gemv_any(WeightFormat f, const std::uint8_t* w, std::size_t rows, std::size_t cols,
                     const std::vector<std::vector<BlockQ8_0>>& acts,
                     const std::vector<std::vector<std::int32_t>>& sums, float* y) {
    const std::size_t nt = acts.size();
    const std::size_t rb = format_row_bytes(f, cols);
    for (std::size_t r = 0; r < rows; ++r) {
        const std::uint8_t* row = w + r * rb;
        for (std::size_t t = 0; t < nt; ++t)
            y[t * rows + r] = dot_row(f, row, acts[t].data(), sums[t].data(), cols);
    }
}


// --- q4_K, panelised ------------------------------------------------------------------------
// The row kernel above unpacks nibbles with a scalar loop and re-reads the same activation
// sub-block once per row. Both are avoidable: the nibbles are two shifts, and sixteen rows can
// share one activation broadcast. That is the layout x1-q4k.inc uses on the engine side (16-row
// panels, super-block of 256), reproduced here on the AVX2 lane.
//
// Panel layout: (superblock, row-panel) -> 16 rows of 148 B each (144 B block + 4 B pad).

inline constexpr std::size_t q4k_panel_rows = 16;
inline constexpr std::size_t q4k_panel_stride = 148;

// 32 unsigned nibbles taken from one 32-byte half (low or high nibbles) against 32 int8 acts.
inline std::int32_t dot_nib_i8_32(const std::uint8_t* half, bool high, const std::int8_t* b) noexcept {
    const __m128i mask = _mm_set1_epi8(0x0F);
    __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(half));
    __m128i hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(half + 16));
    if (high) {
        lo = _mm_and_si128(_mm_srli_epi16(lo, 4), mask);
        hi = _mm_and_si128(_mm_srli_epi16(hi, 4), mask);
    } else {
        lo = _mm_and_si128(lo, mask);
        hi = _mm_and_si128(hi, mask);
    }
    const __m128i bl = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b));
    const __m128i bh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + 16));
    const __m256i p = _mm256_add_epi32(_mm256_madd_epi16(_mm256_cvtepu8_epi16(lo), _mm256_cvtepi8_epi16(bl)),
                                       _mm256_madd_epi16(_mm256_cvtepu8_epi16(hi), _mm256_cvtepi8_epi16(bh)));
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

// Repack row-major q4_K blocks into 16-row panels. rows must be a multiple of 16.
inline void pack_q4k_panels(const std::uint8_t* rows_bytes, std::size_t rows, std::size_t cols,
                            std::vector<std::uint8_t>& panels) {
    const std::size_t nsb = cols / 256;
    const std::size_t npan = rows / q4k_panel_rows;
    const std::size_t rb = nsb * 144;
    panels.assign(nsb * npan * q4k_panel_rows * q4k_panel_stride, 0);
    for (std::size_t j = 0; j < nsb; ++j) {
        for (std::size_t p = 0; p < npan; ++p) {
            std::uint8_t* dst = panels.data() + (j * npan + p) * q4k_panel_rows * q4k_panel_stride;
            for (std::size_t r = 0; r < q4k_panel_rows; ++r)
                std::memcpy(dst + r * q4k_panel_stride,
                            rows_bytes + (p * q4k_panel_rows + r) * rb + j * 144, 144);
        }
    }
}

// One 16-row panel against one activation vector: y[p*16 .. p*16+16).
inline void q4k_panel16(const std::uint8_t* panels, std::size_t npan, std::size_t nsb,
                        std::size_t p, const BlockQ8_0* acts, const std::int32_t* asums,
                        float* y) noexcept {
    {
        float acc[q4k_panel_rows] = {0.0f};
        for (std::size_t j = 0; j < nsb; ++j) {
            const std::uint8_t* base = panels + (j * npan + p) * q4k_panel_rows * q4k_panel_stride;
            // shared across the panel: eight activation sub-blocks, their scales and byte sums
            float asc[8];
            float bsum[8];
            const std::int8_t* aq[8];
            for (int s = 0; s < 8; ++s) {
                const BlockQ8_0& ab = acts[j * 8 + s];
                asc[s] = ab.scale;
                bsum[s] = static_cast<float>(asums[j * 8 + s]);
                aq[s] = ab.qs;
            }
            for (std::size_t r = 0; r < q4k_panel_rows; ++r) {
                const std::uint8_t* row = base + r * q4k_panel_stride;
                std::uint16_t dh, dmh;
                std::memcpy(&dh, row, 2);
                std::memcpy(&dmh, row + 2, 2);
                const float d = f16_to_f32(dh);
                const float dmin = f16_to_f32(dmh);
                const std::uint8_t* scales = row + 4;
                const std::uint8_t* qs = row + 16;
                float sum = 0.0f;
                for (int s = 0; s < 8; ++s) {
                    std::uint8_t sc, m;
                    q4k_scale_min(s, scales, &sc, &m);
                    const std::uint8_t* half = qs + (s / 2) * 32;
                    const std::int32_t isum = dot_nib_i8_32(half, (s & 1) != 0, aq[s]);
                    const float block = d * static_cast<float>(sc) * static_cast<float>(isum) -
                                        dmin * static_cast<float>(m) * bsum[s];
                    sum += asc[s] * block;
                }
                acc[r] += sum;
            }
        }
        std::memcpy(y + p * q4k_panel_rows, acc, sizeof(float) * q4k_panel_rows);
    }
}

inline void gemv_q4k_panels(const std::uint8_t* panels, std::size_t rows, std::size_t cols,
                            const BlockQ8_0* acts, const std::int32_t* asums, float* y) noexcept {
    const std::size_t nsb = cols / 256;
    const std::size_t npan = rows / q4k_panel_rows;
    for (std::size_t p = 0; p < npan; ++p)
        q4k_panel16(panels, npan, nsb, p, acts, asums, y);
}

} // namespace npu
