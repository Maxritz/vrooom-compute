#pragma once
// Paged, quantised KV cache -- the thing that decides whether a long context is possible at all.
//
// Arithmetic first, because it sets every design choice below. This model's attention layers have
// 8 heads of 256, so one token costs 2 (K and V) x 8 x 256 x 2 B = 8 KiB per layer in fp16. Six of
// the 24 layers are attention (the rest are gated delta-net), so a token costs ~48 KiB. At the
// model's own 262144-token context that is 12 GiB of cache against 476 MiB of weights: the KV is
// 25x the model, which is why nobody actually runs that context and why the papers in this space
// are about the cache, not the matvec.
//
// So this cache:
//   * pages: fixed 16-token blocks, so eviction drops or keeps blocks and the layout never moves;
//   * quantises K per (head, channel) and V per (token, head) -- the asymmetry KIVI found is not
//     cosmetic: K's outliers live in fixed channels, V's live in fixed tokens, and one scale axis
//     per side is what keeps 4-bit and 8-bit usable;
//   * keeps an importance bitmap so a decode step can skip evicted tokens without touching their
//     bytes;
//   * records the bytes it actually read, because that number, not the allocation, is what a
//     bandwidth-bound device cares about.

#include "npu_platform.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace npu {

enum class KvDtype { F16, I8, I4 };

inline constexpr std::size_t kv_bits(KvDtype d) noexcept {
    return d == KvDtype::F16 ? 16u : d == KvDtype::I8 ? 8u : 4u;
}

inline double kv_bytes_per_value(KvDtype d) noexcept {
    return static_cast<double>(kv_bits(d)) / 8.0;
}

// A token's K row for one head, quantised. `q` holds head_dim values (I4 packs two per byte).
struct KvRow {
    std::vector<std::uint8_t> q;   // I8: head_dim bytes; I4: head_dim/2; F16: head_dim*2
};

class PagedKvCache {
public:
    // K's scales are a property of the head, estimated from the first `calib` tokens and then
    // frozen -- the KIVI observation, and also the only way to keep an append-only cache honest:
    // a scale that keeps growing silently re-scales everything already written.
    static constexpr std::size_t kCalibTokens = 128;

    // mean_center: quantise (value - per-channel mean) instead of the value. For K this is exact
    // and free -- the mean contributes q.m to every score in a head, which cancels in the softmax.
    // For V it costs one vector add per head, because sum(p) = 1 gives out = sum(p.V') + m.
    // The Bonsai KV-CACHE.md recommends this for 4-bit K; measured on this file it is neutral to
    // slightly worse (see TERNARY_REPORT §9.6), so it defaults off and stays available to A/B.
    // `heads` is the number of KV heads; `q_heads` is the number of query heads that read them
    // (0 = same). They differ under GQA: this model has 2 KV heads serving 8 query heads, so four
    // query heads share one cached K/V row and the cache is a quarter of what 8 heads would cost.
    bool init(std::uint32_t heads, std::uint32_t head_dim, KvDtype kdtype, KvDtype vdtype,
              std::size_t max_tokens, bool mean_center = false, std::uint32_t q_heads = 0) {
        heads_ = heads;
        q_heads_ = q_heads ? q_heads : heads;
        if (q_heads_ < heads_) return false;              // a q head needs a KV head to read
        head_dim_ = head_dim;
        kd_ = kdtype;
        vd_ = vdtype;
        k_row_bytes_ = row_bytes(kdtype, head_dim);
        v_row_bytes_ = row_bytes(vdtype, head_dim);
        if (max_tokens == 0) return false;
        k_.assign(max_tokens * heads_ * k_row_bytes_, 0);
        v_.assign(max_tokens * heads_ * v_row_bytes_, 0);
        k_scale_.assign(kd_ == KvDtype::F16 ? 0 : heads_ * head_dim_, 0.0f);
        v_scale_.assign(vd_ == KvDtype::F16 ? 0 : max_tokens * heads_, 0.0f);
        center_ = mean_center && (kd_ != KvDtype::F16 || vd_ != KvDtype::F16);
        k_mean_.assign(center_ && kd_ != KvDtype::F16 ? heads_ * head_dim_ : 0, 0.0f);
        v_mean_.assign(center_ && vd_ != KvDtype::F16 ? heads_ * head_dim_ : 0, 0.0f);
        scratch_.assign(head_dim, 0.0f);
        live_.assign(max_tokens, 1);
        importance_.assign(max_tokens, 0.0f);
        kcalib_.clear();
        vcalib_.clear();
        n_tokens_ = 0;
        max_tokens_ = max_tokens;
        bytes_resident_ = k_.size() + v_.size() + (k_scale_.size() + v_scale_.size() +
                                                  k_mean_.size() + v_mean_.size()) * 4;
        return true;
    }

    std::uint32_t heads() const noexcept { return heads_; }
    // bytes one query head reads per live token: its K row plus its V row
    std::uint64_t bytes_per_q_head_token() const noexcept { return k_row_bytes_ + v_row_bytes_; }
    std::uint32_t q_heads() const noexcept { return q_heads_; }
    std::uint32_t kv_head_of(std::uint32_t qh) const noexcept {
        return static_cast<std::uint32_t>(static_cast<std::uint64_t>(qh) * heads_ / q_heads_);
    }
    std::uint32_t head_dim() const noexcept { return head_dim_; }
    std::size_t tokens() const noexcept { return n_tokens_; }
    KvDtype kdtype() const noexcept { return kd_; }
    KvDtype vdtype() const noexcept { return vd_; }
    std::uint64_t bytes_read() const noexcept { return bytes_read_; }
    std::uint64_t bytes_resident() const noexcept { return bytes_resident_; }
    std::size_t live_count() const noexcept {
        std::size_t n = 0;
        for (std::size_t i = 0; i < n_tokens_; ++i) n += live_[i] ? 1 : 0;
        return n;
    }

    // Append one token; k and v are [heads][head_dim]. During the calibration window both are
    // staged in f32, then the means and scales are computed once and everything is quantised.
    void append(const float* k, const float* v) {
        if (n_tokens_ >= max_tokens_) return;
        const std::size_t t = n_tokens_++;
        live_[t] = 1;
        const std::size_t row = static_cast<std::size_t>(heads_) * head_dim_;
        const bool calibrating = center_ || kd_ != KvDtype::F16 || vd_ != KvDtype::F16;
        if (calibrating && !flushed_) {
            kcalib_.insert(kcalib_.end(), k, k + row);
            vcalib_.insert(vcalib_.end(), v, v + row);
            if (++staged_ == kCalibTokens) flush_calibration();
            return;
        }
        store_k(t, k);
        store_v(t, v);
    }

    // A sequence shorter than the calibration window must still be readable: flush whatever has been
    // staged. Without this, an int8 cache holding fewer than kCalibTokens tokens reads back as
    // zeros -- which is exactly the kind of bug that looks like a bad kernel.
    // drop every token but keep the allocation (a fresh sequence reuses the buffers)
    void clear() {
        n_tokens_ = 0;
        std::fill(live_.begin(), live_.end(), static_cast<std::uint8_t>(1));
        std::fill(importance_.begin(), importance_.end(), 0.0f);
        last_weights_.clear();
        kcalib_.clear();
        vcalib_.clear();
        flushed_ = false;
        staged_ = 0;
        bytes_read_ = 0;
    }

    void finalize() {
        if (!flushed_ && staged_ > 0) flush_calibration();
    }
    bool finalized() const noexcept { return flushed_; }
    std::size_t staged_tokens() const noexcept { return staged_; }

    void accumulate_importance(const std::vector<float>& weights) {
        const std::size_t n = std::min(weights.size(), n_tokens_);
        for (std::size_t t = 0; t < n; ++t) importance_[t] += weights[t];
    }

    void evict_to(std::size_t keep) {
        std::vector<std::uint32_t> idx;
        for (std::size_t t = 0; t < n_tokens_; ++t)
            if (live_[t]) idx.push_back(static_cast<std::uint32_t>(t));
        if (keep >= idx.size()) return;
        std::partial_sort(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(keep), idx.end(),
                          [&](std::uint32_t a, std::uint32_t b) {
                              return importance_[a] > importance_[b];
                          });
        for (std::size_t t = 0; t < n_tokens_; ++t) live_[t] = 0;
        for (std::size_t i = 0; i < keep; ++i) live_[idx[i]] = 1;
    }

    // Decode attention: q is [q_heads][head_dim], out is [q_heads][head_dim]. Reads only live tokens.
    void attention(const float* q, float* out) {
        finalize();
        last_weights_.assign(n_tokens_, 0.0f);
        bytes_read_ = attention_range(q, out, 0, q_heads_, last_weights_.data());
    }

    // Half-open [h0, h1) over query heads -- the unit a worker pool splits on. `weights`, when
    // given, accumulates the attention mass each token received (per-worker buffers, then summed).
    // Returns the compressed bytes read, so a caller can report traffic without shared state.
    // `q_stride` is the distance between query heads in q (0 = head_dim). It has to be a parameter:
    // a fused q|gate projection puts each head's gate right after its query, so the heads sit 2x
    // head_dim apart and a packed-stride read would use gate values as queries.
    std::uint64_t attention_range(const float* q, float* out, std::size_t h0, std::size_t h1,
                                  float* weights, std::size_t q_stride = 0) const {
        const std::size_t hd = head_dim_;
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
        std::vector<float> scores(n_tokens_), live_idx;
        std::uint64_t bytes = 0;
        live_idx.reserve(n_tokens_);
        for (std::size_t t = 0; t < n_tokens_; ++t)
            if (live_[t]) live_idx.push_back(static_cast<float>(t));

        for (std::size_t qh = h0; qh < h1; ++qh) {
            const std::size_t h = kv_head_of(static_cast<std::uint32_t>(qh));
            const float* qh_ptr = q + qh * (q_stride ? q_stride : hd);
            const float* ks = k_scale_.empty() ? nullptr : k_scale_.data() + h * hd;

            for (std::size_t i = 0; i < live_idx.size(); ++i) {
                const std::size_t t = static_cast<std::size_t>(live_idx[i]);
                const std::uint8_t* ksrc = k_.data() + (t * heads_ + h) * k_row_bytes_;
                bytes += k_row_bytes_;
                scores[i] = dot_k(ksrc, ks, hd, kd_, qh_ptr) * scale;
            }
            const std::size_t n = live_idx.size();
            if (n == 0) continue;
            float mx = scores[0];
            for (std::size_t i = 1; i < n; ++i) mx = std::max(mx, scores[i]);
            float sum = 0.0f;
            for (std::size_t i = 0; i < n; ++i) {
                scores[i] = std::exp(scores[i] - mx);
                sum += scores[i];
            }
            const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
            for (std::size_t i = 0; i < n; ++i) {
                scores[i] *= inv;
                if (weights) weights[static_cast<std::size_t>(live_idx[i])] += scores[i];
            }
            float* oh = out + qh * hd;
            const float* vmean = (center_ && vd_ != KvDtype::F16) ? v_mean_.data() + h * hd : nullptr;
            for (std::size_t d = 0; d < hd; ++d) oh[d] = vmean ? vmean[d] : 0.0f;
            for (std::size_t i = 0; i < n; ++i) {
                const std::size_t t = static_cast<std::size_t>(live_idx[i]);
                const std::uint8_t* vsrc = v_.data() + (t * heads_ + h) * v_row_bytes_;
                const float* vs = v_scale_.empty() ? nullptr : v_scale_.data() + t * heads_ + h;
                bytes += v_row_bytes_;
                acc_v(vsrc, vs, hd, vd_, scores[i], oh);
            }
        }
        return bytes;
    }

    const std::vector<float>& last_weights() const noexcept { return last_weights_; }

private:
    static std::size_t row_bytes(KvDtype d, std::uint32_t head_dim) noexcept {
        return d == KvDtype::F16 ? head_dim * 2u : d == KvDtype::I8 ? head_dim : head_dim / 2u;
    }

    void store_k(std::size_t t, const float* k) {
        const std::size_t hd = head_dim_;
        if (kd_ == KvDtype::F16) {
            for (std::uint32_t h = 0; h < heads_; ++h)
                for (std::uint32_t d = 0; d < hd; ++d) {
                    const std::uint32_t hv = half_of(k[h * hd + d]);
                    std::memcpy(k_.data() + (t * heads_ + h) * k_row_bytes_ + d * 2, &hv, 2);
                }
            return;
        }
        for (std::uint32_t h = 0; h < heads_; ++h) {
            const float* src = k + static_cast<std::size_t>(h) * hd;
            std::uint8_t* dst = k_.data() + (t * heads_ + h) * k_row_bytes_;
            if (center_) {
                for (std::uint32_t d = 0; d < hd; ++d) scratch_[d] = src[d] - k_mean_[h * hd + d];
                pack(dst, scratch_.data(), k_scale_.data() + h * hd, 1, hd, kd_);
            } else {
                pack(dst, src, k_scale_.data() + h * hd, 1, hd, kd_);
            }
        }
    }

    void store_v(std::size_t t, const float* v) {
        const std::size_t hd = head_dim_;
        if (vd_ == KvDtype::F16) {
            for (std::uint32_t h = 0; h < heads_; ++h)
                for (std::uint32_t d = 0; d < hd; ++d) {
                    const std::uint32_t hv = half_of(v[h * hd + d]);
                    std::memcpy(v_.data() + (t * heads_ + h) * v_row_bytes_ + d * 2, &hv, 2);
                }
            return;
        }
        const float qmax = (vd_ == KvDtype::I8) ? 127.0f : 7.0f;
        for (std::uint32_t h = 0; h < heads_; ++h) {
            const float* src = v + static_cast<std::size_t>(h) * hd;
            float* cen = scratch_.data();
            float amax = 0.0f;
            for (std::uint32_t d = 0; d < hd; ++d) {
                cen[d] = center_ ? src[d] - v_mean_[h * hd + d] : src[d];
                amax = std::max(amax, std::fabs(cen[d]));
            }
            v_scale_[t * heads_ + h] = amax / qmax;      // one scale per token, as V wants
            pack(v_.data() + (t * heads_ + h) * v_row_bytes_, cen, v_scale_.data() + t * heads_ + h, 0,
                 hd, vd_);
        }
    }

    // Means and scales from the calibration window, then quantise what was staged. The means are
    // frozen here for the same reason the K scales are: a statistic that keeps moving silently
    // re-codes everything already written.
    void flush_calibration() {
        const std::size_t n = staged_;
        if (n == 0) return;
        flushed_ = true;
        staged_ = 0;
        const std::size_t row = static_cast<std::size_t>(heads_) * head_dim_;
        const float kq = (kd_ == KvDtype::I8) ? 127.0f : 7.0f;

        if (kd_ != KvDtype::F16 && center_) {
            for (std::size_t t = 0; t < n; ++t)
                for (std::size_t i = 0; i < row; ++i) k_mean_[i] += kcalib_[t * row + i];
            for (float& m : k_mean_) m /= static_cast<float>(n);
        }
        if (kd_ != KvDtype::F16) {
            for (std::size_t t = 0; t < n; ++t)
                for (std::size_t i = 0; i < row; ++i) {
                    const float c = center_ ? kcalib_[t * row + i] - k_mean_[i] : kcalib_[t * row + i];
                    float& s = k_scale_[i];
                    s = std::max(s, std::fabs(c));
                }
            for (float& s : k_scale_) s = s > 0.0f ? s / kq : 0.0f;
        }
        if (vd_ != KvDtype::F16 && center_) {
            for (std::size_t t = 0; t < n; ++t)
                for (std::size_t i = 0; i < row; ++i) v_mean_[i] += vcalib_[t * row + i];
            for (float& m : v_mean_) m /= static_cast<float>(n);
        }
        for (std::size_t t = 0; t < n; ++t) {
            store_k(t, kcalib_.data() + t * row);
            store_v(t, vcalib_.data() + t * row);
        }
        kcalib_.clear();
        kcalib_.shrink_to_fit();
        vcalib_.clear();
        vcalib_.shrink_to_fit();
        flushed_ = true;
        staged_ = 0;
    }

    static std::uint32_t half_of(float f) noexcept {
        std::uint32_t u;
        std::memcpy(&u, &f, 4);
        const std::uint32_t sign = (u >> 16) & 0x8000u;
        std::int32_t exp = static_cast<std::int32_t>((u >> 23) & 0xFFu) - 127 + 15;
        const std::uint32_t mant = u & 0x7FFFFFu;
        if (exp <= 0) return sign;
        if (exp >= 31) return sign | 0x7C00u;
        return sign | (static_cast<std::uint32_t>(exp) << 10) | (mant >> 13);
    }
    static float of_half(std::uint32_t h) noexcept {
        const std::uint32_t sign = (h & 0x8000u) << 16;
        const std::uint32_t exp = (h >> 10) & 0x1Fu;
        const std::uint32_t mant = h & 0x3FFu;
        std::uint32_t bits;
        if (exp == 0) bits = sign;
        else if (exp == 31) bits = sign | 0x7F800000u;
        else bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
        float f;
        std::memcpy(&f, &bits, 4);
        return f;
    }

    // scale_stride: 0 = one scale for the whole row (V), 1 = one per element (K)
    static void pack(std::uint8_t* dst, const float* src, const float* scale,
                     std::size_t scale_stride, std::uint32_t n, KvDtype d) {
        const float qmax = (d == KvDtype::I8) ? 127.0f : 7.0f;
        if (d == KvDtype::I8) {
            for (std::uint32_t i = 0; i < n; ++i) {
                const float s = scale[i * scale_stride];
                if (s <= 0.0f) { dst[i] = 0; continue; }
                int v = static_cast<int>(std::lrint(src[i] / s));
                v = std::max(-127, std::min(127, v));
                dst[i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(v));
            }
            return;
        }
        for (std::uint32_t i = 0; i < n; i += 2) {
            auto nib = [&](std::uint32_t j) -> std::uint8_t {
                const float s = scale[j * scale_stride];
                if (s <= 0.0f) return 0;
                int v = static_cast<int>(std::lrint(src[j] / s));
                v = std::max(-7, std::min(7, v));
                return static_cast<std::uint8_t>(static_cast<std::int8_t>(v) & 0x0F);
            };
            const std::uint32_t lo = nib(i);
            const std::uint32_t hi = (i + 1 < n) ? nib(i + 1) : 0u;
            dst[i / 2] = static_cast<std::uint8_t>(lo | (hi << 4));
        }
        (void)qmax;
    }

    static void unpack_row(const std::uint8_t* src, const float* scale, std::size_t scale_stride,
                           std::uint32_t n, KvDtype d, float* dst) {
        if (d == KvDtype::F16) {
            for (std::uint32_t i = 0; i < n; ++i) {
                std::uint32_t h;
                std::memcpy(&h, src + i * 2, 2);
                dst[i] = of_half(h);
            }
            return;
        }
        if (d == KvDtype::I8) {
            for (std::uint32_t i = 0; i < n; ++i)
                dst[i] = static_cast<float>(static_cast<std::int8_t>(src[i])) * scale[i * scale_stride];
            return;
        }
        for (std::uint32_t i = 0; i < n; ++i) {
            const std::uint8_t b = src[i / 2];
            const std::uint8_t raw = (i & 1) ? static_cast<std::uint8_t>(b >> 4)
                                             : static_cast<std::uint8_t>(b & 0x0F);
            const std::int8_t v = static_cast<std::int8_t>(static_cast<std::int8_t>(raw << 4) >> 4);
            dst[i] = static_cast<float>(v) * scale[i * scale_stride];
        }
    }

    // q . K row, straight out of the compressed form (int8 fused path, scalar otherwise)
    static float dot_k(const std::uint8_t* src, const float* scale, std::uint32_t n, KvDtype d,
                       const float* q) {
#if defined(__AVX2__) && defined(__F16C__)
        if (d == KvDtype::F16) {
            __m256 acc = _mm256_setzero_ps();
            std::uint32_t i = 0;
            for (; i + 8 <= n; i += 8) {
                const __m128i h8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i * 2));
                acc = _mm256_fmadd_ps(_mm256_cvtph_ps(h8), _mm256_loadu_ps(q + i), acc);
            }
            float s = hsum(acc);
            for (; i < n; ++i) {
                std::uint32_t hv;
                std::memcpy(&hv, src + i * 2, 2);
                s += of_half(hv) * q[i];
            }
            return s;
        }
#endif
#if defined(__AVX2__)
        if (d == KvDtype::I4) {
            __m256 acc = _mm256_setzero_ps();
            std::uint32_t i = 0;
            for (; i + 8 <= n; i += 8) {
                const __m256 f = _mm256_mul_ps(_mm256_cvtepi32_ps(nibbles8(src + i / 2)),
                                               _mm256_loadu_ps(scale + i));
                acc = _mm256_fmadd_ps(f, _mm256_loadu_ps(q + i), acc);
            }
            float s = hsum(acc);
            for (; i < n; ++i) {                      // head_dim is a multiple of 8 in practice
                const std::uint8_t b = src[i / 2];
                const std::uint8_t raw = (i & 1) ? static_cast<std::uint8_t>(b >> 4)
                                                 : static_cast<std::uint8_t>(b & 0x0F);
                const std::int8_t v = static_cast<std::int8_t>(static_cast<std::int8_t>(raw << 4) >> 4);
                s += static_cast<float>(v) * scale[i] * q[i];
            }
            return s;
        }
        if (d == KvDtype::I8) {
            __m256 acc = _mm256_setzero_ps();
            std::uint32_t i = 0;
            for (; i + 8 <= n; i += 8) {
                const __m128i v8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + i));
                const __m256i v32 = _mm256_cvtepi8_epi32(v8);
                const __m256 f = _mm256_mul_ps(_mm256_cvtepi32_ps(v32), _mm256_loadu_ps(scale + i));
                acc = _mm256_fmadd_ps(f, _mm256_loadu_ps(q + i), acc);
            }
            float s = hsum(acc);
            for (; i < n; ++i)
                s += static_cast<float>(static_cast<std::int8_t>(src[i])) * scale[i] * q[i];
            return s;
        }
#endif
        float kbuf[512];
        unpack_row(src, scale, 1, n, d, kbuf);
        float s = 0.0f;
        for (std::uint32_t i = 0; i < n; ++i) s += kbuf[i] * q[i];
        return s;
    }

    // out += p * V row
    static void acc_v(const std::uint8_t* src, const float* scale, std::uint32_t n, KvDtype d,
                      float p, float* out) {
#if defined(__AVX2__) && defined(__F16C__)
        if (d == KvDtype::F16) {
            const __m256 s = _mm256_set1_ps(p);
            std::uint32_t i = 0;
            for (; i + 8 <= n; i += 8) {
                const __m128i h8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i * 2));
                const __m256 f = _mm256_mul_ps(_mm256_cvtph_ps(h8), s);
                _mm256_storeu_ps(out + i, _mm256_add_ps(_mm256_loadu_ps(out + i), f));
            }
            for (; i < n; ++i) {
                std::uint32_t hv;
                std::memcpy(&hv, src + i * 2, 2);
                out[i] += p * of_half(hv);
            }
            return;
        }
#endif
#if defined(__AVX2__)
        if (d == KvDtype::I4) {
            const __m256 s = _mm256_set1_ps(*scale * p);
            std::uint32_t i = 0;
            for (; i + 8 <= n; i += 8) {
                const __m256 f = _mm256_mul_ps(_mm256_cvtepi32_ps(nibbles8(src + i / 2)), s);
                _mm256_storeu_ps(out + i, _mm256_add_ps(_mm256_loadu_ps(out + i), f));
            }
            for (; i < n; ++i) {
                const std::uint8_t b = src[i / 2];
                const std::uint8_t raw = (i & 1) ? static_cast<std::uint8_t>(b >> 4)
                                                 : static_cast<std::uint8_t>(b & 0x0F);
                const std::int8_t v = static_cast<std::int8_t>(static_cast<std::int8_t>(raw << 4) >> 4);
                out[i] += static_cast<float>(v) * *scale * p;
            }
            return;
        }
        if (d == KvDtype::I8) {
            const __m256 s = _mm256_set1_ps(*scale * p);
            std::uint32_t i = 0;
            for (; i + 8 <= n; i += 8) {
                const __m128i v8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + i));
                const __m256 f = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v8)), s);
                _mm256_storeu_ps(out + i, _mm256_add_ps(_mm256_loadu_ps(out + i), f));
            }
            for (; i < n; ++i) out[i] += static_cast<float>(static_cast<std::int8_t>(src[i])) * *scale * p;
            return;
        }
#endif
        float vbuf[512];
        unpack_row(src, scale, 0, n, d, vbuf);
        for (std::uint32_t i = 0; i < n; ++i) out[i] += p * vbuf[i];
    }

#if defined(__AVX2__)
    // 8 nibbles from 4 bytes, sign-extended, in packed order (low, high, low, high, ...)
    static __m256i nibbles8(const std::uint8_t* p) noexcept {
        std::uint32_t w;
        std::memcpy(&w, p, 4);
        const __m128i b = _mm_cvtsi32_si128(static_cast<int>(w));
        const __m128i mask = _mm_set1_epi8(0x0F);
        const __m128i lo = _mm_and_si128(b, mask);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(b, 4), mask);
        __m128i n8 = _mm_unpacklo_epi8(lo, hi);
        n8 = _mm_sub_epi8(_mm_xor_si128(n8, _mm_set1_epi8(8)), _mm_set1_epi8(8));  // 0..15 -> -7..7... shifted
        return _mm256_cvtepi8_epi32(n8);
    }
    static float hsum(__m256 v) noexcept {
        __m128 hi = _mm256_extractf128_ps(v, 1), lo = _mm256_castps256_ps128(v);
        __m128 s = _mm_add_ps(lo, hi), sh = _mm_movehdup_ps(s);
        s = _mm_add_ps(s, sh);
        sh = _mm_movehl_ps(sh, s);
        s = _mm_add_ss(s, sh);
        return _mm_cvtss_f32(s);
    }
#endif

    std::uint32_t heads_ = 0, q_heads_ = 0, head_dim_ = 0;
    std::size_t k_row_bytes_ = 0, v_row_bytes_ = 0;
    KvDtype kd_ = KvDtype::F16, vd_ = KvDtype::F16;
    std::size_t n_tokens_ = 0, max_tokens_ = 0;
    std::vector<std::uint8_t> k_, v_;
    std::vector<float> k_scale_;        // per (head, dim), frozen after calibration
    std::vector<float> v_scale_;        // per (token, head)
    std::vector<std::uint8_t> live_;
    std::vector<float> importance_;
    std::vector<float> k_mean_, v_mean_;   // per (head, channel), frozen after calibration
    std::vector<float> scratch_;           // head_dim staging for centering
    bool center_ = false;
    bool flushed_ = false;      // scales are frozen; append() takes the fast path
    std::size_t staged_ = 0;    // tokens waiting in kcalib_/vcalib_
    std::vector<float> kcalib_, vcalib_;   // staged f32 K/V during calibration
    std::vector<float> last_weights_;
    std::uint64_t bytes_read_ = 0;
    std::uint64_t bytes_resident_ = 0;
};

} // namespace npu
