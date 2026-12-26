#pragma once
// NpuDevice -- the surface an engine actually calls.
//
// Owns the mapping, the worker pool, the arenas and the packed device image; the frontend never
// touches a kernel. Everything here is one method away from a decode step.

#include "npu_arena.hpp"
#include "npu_batch.hpp"
#include "npu_draft.hpp"
#include "npu_gguf.hpp"
#include "npu_head.hpp"
#include "npu_platform.hpp"
#include "npu_pool.hpp"
#include "npu_sampling.hpp"
#include "npu_ternary.hpp"
#include "npu_tune.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace npu {

struct DeviceTensor {
    std::string    name;
    std::uint8_t*  codes  = nullptr;
    std::uint16_t* scales = nullptr;
    std::size_t    rows = 0, cols = 0;
    std::size_t    bytes = 0;
};

class NpuDevice {
public:
    NpuDevice() = default;
    ~NpuDevice() { close(); }
    NpuDevice(const NpuDevice&) = delete;
    NpuDevice& operator=(const NpuDevice&) = delete;

    // ---- lifecycle -------------------------------------------------------------------------
    bool open(const char* gguf_path, bool pin_threads = true) noexcept {
        close();
        profile_ = probe();
        pool_ = new WorkerPool(profile_.workers, pin_threads);
        if (!model_.open(gguf_path)) { close(); return false; }

        for (const auto& t : model_.tensors()) {
            if (t.type != GGMLType::PTQ1_0 || t.dims.size() != 2) continue;
            DeviceTensor d;
            d.name = t.name;
            d.rows = t.dims[1];
            d.cols = t.dims[0];
            const std::size_t cb = ternary_packed_bytes(d.rows, d.cols);
            const std::size_t sb = ternary_scale_count(d.rows, d.cols) * sizeof(std::uint16_t);
            d.codes  = static_cast<std::uint8_t*>(aligned_alloc_bytes(cb + 64, CACHE_LINE));
            d.scales = static_cast<std::uint16_t*>(aligned_alloc_bytes(sb + 64, CACHE_LINE));
            if (!d.codes || !d.scales) return false;
            pack_ternary_panels(static_cast<const BlockPTQ1_0*>(t.data), d.cols / QK_PTQ1_0,
                                d.codes, d.scales, d.rows, d.cols, pool_);
            d.bytes = cb + sb;
            index_[d.name] = tensors_.size();
            tensors_.push_back(d);
            device_bytes_ += d.bytes;
        }
        return !tensors_.empty();
    }

    void close() noexcept {
        for (auto& d : tensors_) {
            aligned_free_bytes(d.codes);
            aligned_free_bytes(d.scales);
        }
        tensors_.clear();
        index_.clear();
        model_.close();
        aligned_free_bytes(act_pool_);   act_pool_ = nullptr;   act_pool_bytes_ = 0;
        aligned_free_bytes(sweep_pool_); sweep_pool_ = nullptr; sweep_pool_bytes_ = 0;
        delete pool_;
        pool_ = nullptr;
        device_bytes_ = 0;
    }

    // ---- info ------------------------------------------------------------------------------
    const NpuProfile& profile() const noexcept { return profile_; }
    std::size_t device_bytes() const noexcept { return device_bytes_; }
    const std::vector<DeviceTensor>& tensors() const noexcept { return tensors_; }
    const GGUFModel& model() const noexcept { return model_; }

    const DeviceTensor* tensor(const std::string& name) const noexcept {
        auto it = index_.find(name);
        return it == index_.end() ? nullptr : &tensors_[it->second];
    }

    // ---- compute ---------------------------------------------------------------------------
    // y[rows] = W[name] * x[cols]. Activation is quantised on the device.
    bool matvec(const std::string& name, const float* x, float* y) noexcept {
        const DeviceTensor* t = tensor(name);
        if (!t) return false;
        ActQ8 a{};
        if (!make_acts(t->cols, a)) return false;
        quantize_acts(x, a, t->cols);
        gemv_ternary(t->codes, t->scales, a, y, t->rows, t->cols, pool_);
        return true;
    }

    // Same weights, `n_tokens` activations in one pass: y[t * rows + r].
    bool matvec_multi(const std::string& name, const float* const* xs, std::size_t n_tokens,
                      float* y) noexcept {
        const DeviceTensor* t = tensor(name);
        if (!t || n_tokens == 0) return false;
        const std::size_t nb = t->cols / QK8_0;
        // Aligned scratch: quantized blocks must not be viewed through a byte buffer whose
        // alignment the compiler is free to assume nothing about.
        const std::size_t want = n_tokens * nb * (sizeof(BlockQ8_0) + sizeof(std::int32_t)) + CACHE_LINE;
        if (act_pool_bytes_ < want) {
            aligned_free_bytes(act_pool_);
            act_pool_ = static_cast<std::uint8_t*>(aligned_alloc_bytes(want, CACHE_LINE));
            act_pool_bytes_ = act_pool_ ? want : 0;
            if (!act_pool_) return false;
        }
        std::memset(act_pool_, 0, want);
        auto* blocks = reinterpret_cast<BlockQ8_0*>(act_pool_);
        auto* sums   = reinterpret_cast<std::int32_t*>(act_pool_ + n_tokens * nb * sizeof(BlockQ8_0));
        std::vector<ActQ8> acts(n_tokens);
        for (std::size_t i = 0; i < n_tokens; ++i) {
            acts[i] = ActQ8{blocks + i * nb, sums + i * nb};
            quantize_acts(xs[i], acts[i], t->cols);
        }
        gemm_ternary(t->codes, t->scales, acts.data(), y, t->rows, t->cols, n_tokens, pool_);
        return true;
    }

    // Output head. The exact path is the default: npu_head_bench shows that screening only pays
    // at preview steps where its top-1 stops matching the exact head, so it stays opt-in.
    LmHeadResult lm_head(const std::string& name, const float* x, float* logits,
                         const HeadScreenConfig& cfg, bool screened = false) noexcept {
        const DeviceTensor* t = tensor(name);
        LmHeadResult res;
        if (!t) return res;
        ActQ8 a{};
        if (!make_acts(t->cols, a)) return res;
        quantize_acts(x, a, t->cols);
        if (!screened) {
            lm_head_full(t->codes, t->scales, a, logits, t->rows, t->cols, pool_);
            res.bytes_read = res.bytes_full = t->bytes;
            res.shortlisted = t->rows;
            return res;
        }
        head_scratch_.resize(t->rows);
        res = lm_head_screened(t->codes, t->scales, a, logits, t->rows, t->cols, cfg,
                               head_scratch_.data(), pool_);
        return res;
    }

    // One decode step's worth of matvecs as a single batched dispatch. `act_for` fills the
    // activation for a tensor (call quantize_acts inside it), `out_for` returns its output.
    template <class ActFn, class OutFn>
    void sweep(ActFn&& act_for, OutFn&& out_for) {
        std::size_t total_blocks = 0;
        for (auto& d : tensors_) total_blocks += d.cols / QK8_0;
        if (total_blocks == 0) return;
        const std::size_t want = total_blocks * (sizeof(BlockQ8_0) + sizeof(std::int32_t)) + CACHE_LINE;
        if (sweep_pool_bytes_ < want) {
            aligned_free_bytes(sweep_pool_);
            sweep_pool_ = static_cast<std::uint8_t*>(aligned_alloc_bytes(want, CACHE_LINE));
            sweep_pool_bytes_ = sweep_pool_ ? want : 0;
            if (!sweep_pool_) return;
        }
        std::memset(sweep_pool_, 0, want);
        auto* blocks = reinterpret_cast<BlockQ8_0*>(sweep_pool_);
        auto* sums   = reinterpret_cast<std::int32_t*>(sweep_pool_ + total_blocks * sizeof(BlockQ8_0));
        sweep_acts_.assign(tensors_.size(), ActQ8{});
        jobs_.clear();
        jobs_.reserve(tensors_.size());
        std::size_t off = 0;
        for (std::size_t i = 0; i < tensors_.size(); ++i) {
            auto& d = tensors_[i];
            sweep_acts_[i] = ActQ8{blocks + off, sums + off};
            off += d.cols / QK8_0;
            act_for(d, sweep_acts_[i]);
            jobs_.push_back(TernaryJob{d.codes, d.scales, &sweep_acts_[i], out_for(d), d.rows, d.cols});
        }
        gemv_ternary_batch(jobs_.data(), jobs_.size(), pool_);
    }

    std::size_t sample(float* logits, std::size_t n, const SampleParams& p, Rng& rng) noexcept {
        sample_scratch_.resize(n);
        return sample_top(logits, n, p, rng, sample_scratch_.data());
    }

    NGramDrafter& drafter() noexcept { return drafter_; }

    // Continuous batching over this device: the batcher needs only the measured sweep cost, which
    // npu_batch_bench fits from real sweeps (defaults are that fit on a 2-thread Zen 3 VM).
    ContinuousBatcher make_batcher(std::size_t max_batch, std::size_t prefill_chunk = 64,
                                   SweepCost cost = SweepCost{35.6, 22.4}) const noexcept {
        return ContinuousBatcher(max_batch, prefill_chunk, cost);
    }

    WorkerPool* pool() const noexcept { return pool_; }

private:
    bool make_acts(std::size_t cols, ActQ8& out) noexcept {
        const std::size_t nb = cols / QK8_0;
        if (nb == 0) return false;
        if (act_scratch_.size() < nb) {
            act_scratch_.assign(nb, BlockQ8_0{});
            act_sums_.assign(nb, 0);
        }
        out = ActQ8{act_scratch_.data(), act_sums_.data()};
        return true;
    }

    GGUFModel    model_;
    WorkerPool*  pool_ = nullptr;
    NpuProfile   profile_{};
    std::vector<DeviceTensor> tensors_;
    std::unordered_map<std::string, std::size_t> index_;
    std::size_t  device_bytes_ = 0;

    std::vector<BlockQ8_0> act_scratch_;
    std::vector<std::int32_t> act_sums_;
    std::uint8_t* act_pool_ = nullptr;
    std::size_t   act_pool_bytes_ = 0;
    std::vector<float> head_scratch_;
    std::vector<float> sample_scratch_;
    std::vector<TernaryJob> jobs_;
    std::vector<ActQ8> sweep_acts_;
    std::uint8_t* sweep_pool_ = nullptr;
    std::size_t   sweep_pool_bytes_ = 0;
    NGramDrafter drafter_{3, 5};
};

} // namespace npu
