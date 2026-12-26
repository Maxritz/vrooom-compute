#pragma once
// Full attention on the device: projections, RoPE, GQA over the paged cache, gating, output.
//
// The geometry is not a guess -- it comes from the GGUF metadata of the file this repo ships
// against, and it contradicts what the tensor list suggests at a glance:
//
//   qwen35.attention.head_count     = 8      (query heads)
//   qwen35.attention.head_count_kv  = 2      (KV heads -- GQA, 4 query heads per KV head)
//   qwen35.attention.key_length     = 256
//   qwen35.attention.value_length   = 256
//   qwen35.rope.dimension_count     = 64     (partial rotary, 64 of 256)
//   qwen35.rope.freq_base           = 1e7
//   qwen35.full_attention_interval  = 4      (only blocks 3,7,11,15,19,23 are attention)
//
// So `blk.0.attn_qkv` (6144x2048) is *not* an attention projection: block 0 is a gated delta-net
// block, whose fused q|k|v feeds an SSM (it has `ssm_out`, not `attn_output`). The attention blocks
// carry separate attn_q (4096 = 8 heads x [q 256 | gate 256]), attn_k (512 = 2 x 256), attn_v
// (512 = 2 x 256), attn_output (2048x2048) and attn_gate (2048x2048). Reading the fused QKV as if it
// were the attention geometry overstates the KV cache by 4x.
//
// What this gives you: a decode step whose cost is the whole attention block -- three projections
// plus the KV cache read plus the output projection -- measured on the same worker pool that streams
// the weights, so the cache read and the weight stream face the same bandwidth budget.

#include "npu_device.hpp"
#include "npu_kvcache.hpp"
#include "npu_pool.hpp"
#include "npu_ternary.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace npu {

struct AttnGeometry {
    std::size_t hidden = 2048;
    std::size_t q_heads = 8;
    std::size_t kv_heads = 2;
    std::size_t head_dim = 256;
    std::size_t rope_dims = 64;
    float rope_theta = 1.0e7f;
    bool per_head_gate = true;     // attn_q carries [q | gate] per head (qwen3-next layout)
    bool block_gate = true;        // attn_gate gates the whole block output, sigmoid
};

struct AttnTiming {
    double proj_ms = 0.0, rope_ms = 0.0, cache_ms = 0.0, attn_ms = 0.0, out_ms = 0.0;
    double total() const noexcept { return proj_ms + rope_ms + cache_ms + attn_ms + out_ms; }
};

class DeviceAttentionBlock {
public:
    // Blk is the block index (3, 7, 11, 15, 19 or 23 for this model).
    bool open(NpuDevice& dev, std::size_t blk, const AttnGeometry& g, KvDtype kd, KvDtype vd,
              std::size_t max_tokens, WorkerPool* pool) {
        g_ = g;
        pool_ = pool;
        wq_ = dev.tensor("blk." + std::to_string(blk) + ".attn_q.weight");
        wk_ = dev.tensor("blk." + std::to_string(blk) + ".attn_k.weight");
        wv_ = dev.tensor("blk." + std::to_string(blk) + ".attn_v.weight");
        wo_ = dev.tensor("blk." + std::to_string(blk) + ".attn_output.weight");
        wg_ = dev.tensor("blk." + std::to_string(blk) + ".attn_gate.weight");
        if (!wq_ || !wk_ || !wv_ || !wo_) return false;
        if (wq_->rows != g.q_heads * (g.per_head_gate ? 2 : 1) * g.head_dim) return false;
        if (wk_->rows != g.kv_heads * g.head_dim || wv_->rows != g.kv_heads * g.head_dim) return false;
        if (wo_->rows != g.hidden || wo_->cols != g.q_heads * g.head_dim) return false;
        if (!cache_.init(static_cast<std::uint32_t>(g.kv_heads), static_cast<std::uint32_t>(g.head_dim),
                         kd, vd, max_tokens, /*mean_center=*/false,
                         static_cast<std::uint32_t>(g.q_heads)))
            return false;

        const std::size_t q_rows = g.q_heads * (g.per_head_gate ? 2 : 1) * g.head_dim;
        q_.assign(q_rows, 0.0f);
        k_.assign(g.kv_heads * g.head_dim, 0.0f);
        v_.assign(g.kv_heads * g.head_dim, 0.0f);
        attn_.assign(g.q_heads * g.head_dim, 0.0f);
        y_lin_.assign(g.hidden, 0.0f);
        gate_.assign(g.hidden, 0.0f);
        act_blocks_.assign(g.hidden / 32, BlockQ8_0{});
        act_sums_.assign(g.hidden / 32, 0);
        pos_ = 0;
        return true;
    }

    // one decode step: x (hidden f32) -> y (hidden f32); appends this token to the KV cache
    void step(const float* x, float* y) {
        using Clock = std::chrono::steady_clock;
        const std::size_t hd = g_.head_dim;
        ActQ8 act{act_blocks_.data(), act_sums_.data()};
        quantize_acts(x, act, g_.hidden);

        auto t0 = Clock::now();
        proj(wq_, act, q_.data());
        proj(wk_, act, k_.data());
        proj(wv_, act, v_.data());
        if (g_.block_gate && wg_) proj(wg_, act, gate_.data());
        t_proj_ = ms(t0);

        t0 = Clock::now();
        const std::size_t qstride = g_.per_head_gate ? 2 * hd : hd;
        rope(q_.data(), g_.q_heads, qstride, hd, pos_);
        rope(k_.data(), g_.kv_heads, hd, hd, pos_);
        t_rope_ = ms(t0);

        t0 = Clock::now();
        cache_.append(k_.data(), v_.data());
        cache_.finalize();          // a short sequence (or the first token) must still be readable
        t_cache_ = ms(t0);

        t0 = Clock::now();
        if (pool_) {
            // heads are independent: split the query heads across the pool, each reading the KV
            // head(s) it maps to. The barrier is the only shared state.
            WorkerPool* pool = pool_;
            const std::size_t qs = g_.per_head_gate ? 2 * hd : hd;
            pool->parallel_for(g_.q_heads, [&](std::size_t b, std::size_t e, WorkerContext&) {
                cache_.attention_range(q_.data(), attn_.data(), b, e, nullptr, qs);
            });
        } else {
            const std::size_t qs = g_.per_head_gate ? 2 * hd : hd;
            cache_.attention_range(q_.data(), attn_.data(), 0, g_.q_heads, nullptr, qs);
        }
        attn_bytes_ = static_cast<std::uint64_t>(cache_.live_count()) * g_.q_heads *
                      cache_.bytes_per_q_head_token();
        if (g_.per_head_gate)
            for (std::size_t h = 0; h < g_.q_heads; ++h) {
                const float* gp = q_.data() + h * qstride + hd;      // each head's gate rows
                float* ah = attn_.data() + h * hd;
                for (std::size_t d = 0; d < hd; ++d) ah[d] *= sigmoid(gp[d]);
            }
        t_attn_ = ms(t0);

        t0 = Clock::now();
        proj(wo_, ActQ8{act_blocks_.data(), act_sums_.data()}, y_lin_.data(), attn_.data(),
             g_.q_heads * hd);
        if (g_.block_gate && wg_)
            for (std::size_t i = 0; i < g_.hidden; ++i) y_lin_[i] *= sigmoid(gate_[i]);
        std::copy(y_lin_.begin(), y_lin_.end(), y);
        t_out_ = ms(t0);

        timing_.proj_ms += t_proj_;
        timing_.rope_ms += t_rope_;
        timing_.cache_ms += t_cache_;
        timing_.attn_ms += t_attn_;
        timing_.out_ms += t_out_;
        ++pos_;
    }

    // Projections only, for an independent reference path in the bench: same kernels, so a
    // discrepancy in the reference comparison isolates RoPE / GQA / softmax / gating.
    void project_qkv(const float* x, std::vector<float>& q, std::vector<float>& k,
                     std::vector<float>& v, std::vector<float>& gate) {
        ActQ8 act{act_blocks_.data(), act_sums_.data()};
        quantize_acts(x, act, g_.hidden);
        q.assign(q_.size(), 0.0f);
        k.assign(k_.size(), 0.0f);
        v.assign(v_.size(), 0.0f);
        gate.assign(g_.hidden, 0.0f);
        proj(wq_, act, q.data());
        proj(wk_, act, k.data());
        proj(wv_, act, v.data());
        if (g_.block_gate && wg_) proj(wg_, act, gate.data());
    }

    // Output projection + block gate, exposed so the reference path can reuse the trusted kernel
    void output_proj(const float* attn_in, const float* gate, float* y) {
        const std::size_t cols = g_.q_heads * g_.head_dim;
        ActQ8 act{act_blocks_.data(), act_sums_.data()};
        quantize_acts(attn_in, act, cols);
        proj(wo_, act, y, attn_in, cols);
        if (g_.block_gate && wg_)
            for (std::size_t i = 0; i < g_.hidden; ++i) y[i] *= sigmoid(gate[i]);
    }

    static void rope_scalar(float* x, std::size_t heads, std::size_t stride, std::size_t head_dim,
                            std::size_t rope_dims, float theta, std::size_t pos) {
        const std::size_t half = rope_dims / 2;
        for (std::size_t h = 0; h < heads; ++h)
            for (std::size_t i = 0; i < half; ++i) {
                const float freq = std::pow(theta, -2.0f * static_cast<float>(i) /
                                                       static_cast<float>(rope_dims));
                const float ang = static_cast<float>(pos) * freq;
                const float c = std::cos(ang), s = std::sin(ang);
                float& a = x[h * stride + 2 * i];
                float& b = x[h * stride + 2 * i + 1];
                const float na = a * c - b * s;
                const float nb = a * s + b * c;
                a = na;
                b = nb;
            }
    }

    void reset() {
        cache_.clear();
        pos_ = 0;
        timing_ = AttnTiming{};
    }
    std::size_t position() const noexcept { return pos_; }
    std::uint64_t attn_bytes() const noexcept { return attn_bytes_; }
    const PagedKvCache& cache() const noexcept { return cache_; }
    PagedKvCache& cache_mut() noexcept { return cache_; }
    const std::vector<float>& last_attn() const noexcept { return attn_; }
    // bytes one step streams from weights: this block's five tensors
    std::size_t weight_bytes() const noexcept {
        std::size_t b = 0;
        for (const DeviceTensor* t : {wq_, wk_, wv_, wo_, wg_}) if (t) b += t->bytes;
        return b;
    }
    const AttnTiming& timing() const noexcept { return timing_; }
    const AttnGeometry& geometry() const noexcept { return g_; }

private:
    static double ms(std::chrono::steady_clock::time_point t) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
    }
    static float sigmoid(float z) { return 1.0f / (1.0f + std::exp(-z)); }

    void proj(const DeviceTensor* t, const ActQ8& act, float* y) const {
        gemv_ternary_rows(t->codes, t->scales, act, y, 0, t->rows, t->cols);
    }
    // the same projection but with the activation quantised for a different width (attn -> hidden)
    void proj(const DeviceTensor* t, const ActQ8& act, float* y, const float* src,
              std::size_t src_cols) const {
        (void)act;
        (void)src_cols;
        std::vector<BlockQ8_0> blocks(t->cols / 32);
        std::vector<std::int32_t> sums(t->cols / 32);
        ActQ8 a{blocks.data(), sums.data()};
        quantize_acts(src, a, t->cols);
        gemv_ternary_rows(t->codes, t->scales, a, y, 0, t->rows, t->cols);
    }
    void rope(float* x, std::size_t heads, std::size_t stride, std::size_t head_dim,
              std::size_t pos) const {
        rope_scalar(x, heads, stride, head_dim, g_.rope_dims, g_.rope_theta, pos);
    }

    AttnGeometry g_{};
    WorkerPool* pool_ = nullptr;
    const DeviceTensor *wq_ = nullptr, *wk_ = nullptr, *wv_ = nullptr, *wo_ = nullptr, *wg_ = nullptr;
    PagedKvCache cache_;
    std::vector<float> q_, k_, v_, attn_, y_lin_, gate_;
    std::vector<BlockQ8_0> act_blocks_;
    std::vector<std::int32_t> act_sums_;
    std::size_t pos_ = 0;
    std::uint64_t attn_bytes_ = 0;
    AttnTiming timing_{};
    double t_proj_ = 0, t_rope_ = 0, t_cache_ = 0, t_attn_ = 0, t_out_ = 0;
};

} // namespace npu
