// Does the trit unpack belong inside the token loop?
//
// The device's ternary kernel extracts four 2-bit planes from each 32-byte code word *per token*
// (and, shift, maddubs, madd x4). A panel pass covers M tokens against the same weight word, so the
// extraction is repeated M times for data that does not change. This measures the two shapes on the
// same bytes: unpack inside the token loop (today) versus unpack once into registers and run the M
// tokens against those registers. No memory layout change, no format change -- only loop order.
//
//   g++ -O2 -mavx2 -mfma -mf16c npu/src/npu_unpack_bench.cpp -o /tmp/unpack_bench && /tmp/unpack_bench
#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
static double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

constexpr int kRows = 512;          // rows of one tensor, streamed per pass
constexpr int kCols = 6144;         // Bonsai ffn width: 48 code words of 128 weights
constexpr int kWords = kCols / 128;
constexpr int kMaxTok = 16;

// packed codes: per (row, word) 32 bytes, byte i holds weights i, i+32, i+64, i+96 as 2-bit codes.
// acts: per (token, word) 4 planes x 32 signed bytes, one plane per 2-bit position.
static inline __m256i expand_plane(const __m256i v, int p) {
    const __m256i m3 = _mm256_set1_epi8(3);
    if (p == 0) return _mm256_and_si256(v, m3);
    return _mm256_and_si256(_mm256_srli_epi16(v, 2 * p), m3);
}

// today: unpack inside the token loop
template <int M>
static void gemv_unpack_inner(const std::uint8_t* packed, const std::int8_t* acts, float* out) {
    const __m256i ones = _mm256_set1_epi16(1);
    for (int r = 0; r < kRows; ++r) {
        __m256i acc[M];
        for (int t = 0; t < M; ++t) acc[t] = _mm256_setzero_si256();
        const std::uint8_t* row = packed + static_cast<std::size_t>(r) * kWords * 32;
        for (int w = 0; w < kWords; ++w) {
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + w * 32));
            for (int t = 0; t < M; ++t) {
                const std::int8_t* a = acts + (static_cast<std::size_t>(t) * kWords + w) * 128;
                for (int p = 0; p < 4; ++p) {
                    const __m256i c = expand_plane(v, p);
                    const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + p * 32));
                    acc[t] = _mm256_add_epi32(
                        acc[t], _mm256_madd_epi16(_mm256_maddubs_epi16(c, av), ones));
                }
            }
        }
        for (int t = 0; t < M; ++t) {
            const __m128i s = _mm_add_epi32(_mm256_castsi256_si128(acc[t]),
                                            _mm256_extracti128_si256(acc[t], 1));
            const __m128i q = _mm_hadd_epi32(_mm_hadd_epi32(s, s), s);
            out[t * kRows + r] = static_cast<float>(_mm_cvtsi128_si32(q));
        }
    }
}

// proposed: unpack once per (row, word), run the M tokens against the registers
template <int M>
static void gemv_unpack_hoisted(const std::uint8_t* packed, const std::int8_t* acts, float* out) {
    const __m256i ones = _mm256_set1_epi16(1);
    for (int r = 0; r < kRows; ++r) {
        __m256i acc[M];
        for (int t = 0; t < M; ++t) acc[t] = _mm256_setzero_si256();
        const std::uint8_t* row = packed + static_cast<std::size_t>(r) * kWords * 32;
        for (int w = 0; w < kWords; ++w) {
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + w * 32));
            const __m256i c0 = expand_plane(v, 0), c1 = expand_plane(v, 1);
            const __m256i c2 = expand_plane(v, 2), c3 = expand_plane(v, 3);
            for (int t = 0; t < M; ++t) {
                const std::int8_t* a = acts + (static_cast<std::size_t>(t) * kWords + w) * 128;
                const __m256i *a0 = reinterpret_cast<const __m256i*>(a);
                const __m256i *a1 = reinterpret_cast<const __m256i*>(a + 32);
                const __m256i *a2 = reinterpret_cast<const __m256i*>(a + 64);
                const __m256i *a3 = reinterpret_cast<const __m256i*>(a + 96);
                const __m256i m0 = _mm256_maddubs_epi16(c0, _mm256_loadu_si256(a0));
                const __m256i m1 = _mm256_maddubs_epi16(c1, _mm256_loadu_si256(a1));
                const __m256i m2 = _mm256_maddubs_epi16(c2, _mm256_loadu_si256(a2));
                const __m256i m3 = _mm256_maddubs_epi16(c3, _mm256_loadu_si256(a3));
                acc[t] = _mm256_add_epi32(acc[t], _mm256_madd_epi16(
                                                    _mm256_add_epi16(_mm256_add_epi16(m0, m1),
                                                                     _mm256_add_epi16(m2, m3)),
                                                    ones));
            }
        }
        for (int t = 0; t < M; ++t) {
            const __m128i s = _mm_add_epi32(_mm256_castsi256_si128(acc[t]),
                                            _mm256_extracti128_si256(acc[t], 1));
            const __m128i q = _mm_hadd_epi32(_mm_hadd_epi32(s, s), s);
            out[t * kRows + r] = static_cast<float>(_mm_cvtsi128_si32(q));
        }
    }
}

template <int M>
static void measure(const std::uint8_t* packed, const std::int8_t* acts, std::vector<float>& a,
                    std::vector<float>& b, double& ta, double& tb) {
    ta = tb = 1e30;
    for (int rep = 0; rep < 5; ++rep) {
        Clock::time_point c0 = Clock::now();
        gemv_unpack_inner<M>(packed, acts, a.data());
        ta = std::min(ta, ms_since(c0));
        c0 = Clock::now();
        gemv_unpack_hoisted<M>(packed, acts, b.data());
        tb = std::min(tb, ms_since(c0));
    }
}

int main() {
    std::vector<std::uint8_t> packed(static_cast<std::size_t>(kRows) * kWords * 32);
    std::uint32_t s = 12345;
    for (auto& v : packed) {
        s = s * 1664525u + 1013904223u;
        v = static_cast<std::uint8_t>(s >> 24);
    }
    std::vector<std::int8_t> acts(static_cast<std::size_t>(kMaxTok) * kWords * 128);
    for (auto& v : acts) {
        s = s * 1664525u + 1013904223u;
        v = static_cast<std::int8_t>(static_cast<int>(s >> 28) - 8);
    }
    std::vector<float> a(static_cast<std::size_t>(kMaxTok) * kRows), b(a.size());

    // agreement first: both shapes must produce the same numbers as each other
    std::printf("tokens   unpack-in-loop   unpack-hoisted      gain\n");
    double base = 0.0;
    for (int M : {1, 2, 4, 8, 16}) {
        double ta = 0.0, tb = 0.0;
        std::string dummy;
        switch (M) {
            case 1:  measure<1>(packed.data(), acts.data(), a, b, ta, tb); break;
            case 2:  measure<2>(packed.data(), acts.data(), a, b, ta, tb); break;
            case 4:  measure<4>(packed.data(), acts.data(), a, b, ta, tb); break;
            case 8:  measure<8>(packed.data(), acts.data(), a, b, ta, tb); break;
            default: measure<16>(packed.data(), acts.data(), a, b, ta, tb); break;
        }
        double worst = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i)
            worst = std::max(worst, static_cast<double>(std::abs(a[i] - b[i]) / std::max(1.0f, std::abs(a[i]))));
        if (M == 1) base = ta;
        std::printf("%5d   %8.2f ms      %8.2f ms   %5.2fx   (%6.2f tok/s at M=%d, rel %.1e)\n", M, ta,
                    tb, ta / tb, 1000.0 * M / tb, M, worst);
    }
    (void)base;
    return 0;
}
