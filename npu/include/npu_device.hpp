#pragma once
// NpuDevice -- the surface an engine actually calls.
//
// Owns the mapping, the worker pool, the arenas and the packed device image; the frontend never
// touches a kernel. Everything here is one method away from a decode step.

#include "npu_arena.hpp"
#include "npu_batch.hpp"
#include "npu_sched.hpp"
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
    bool           split_alloc = false;   // owns its own buffers instead of a slice of the arena
};

inline std::size_t align_up(std::size_t v, std::size_t a = CACHE_LINE) noexcept {
    return (v + a - 1) / a * a;
}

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

        // One arena for the whole image: every code block and every scale block lives in a single
        // contiguous allocation, tensor after tensor, in load order.
        //
        // Measured honestly: this is NOT a speed win. Three alternating runs of the decode sweep
        // gave M=1 31.1 ms split vs 33.3 ms arena and M=512 6471 ms vs 6336 ms -- both inside this
        // box's noise. It stays because one region is what shared instances, mlock and NUMA
        // placement need; the 302 allocations were not the bottleneck. NPU_IMAGE_SPLIT=1 restores
        // the old per-tensor allocation for A/B.
        const bool split_alloc = std::getenv("NPU_IMAGE_SPLIT") != nullptr;
        std::vector<const GGUFTensor*> picked;
        std::size_t total = 0;
        for (const auto& t : model_.tensors()) {
            if (t.type != GGMLType::PTQ1_0 || t.dims.size() != 2) continue;
            picked.push_back(&t);
            total += align_up(ternary_packed_bytes(t.dims[1], t.dims[0])) +
                     align_up(ternary_scale_count(t.dims[1], t.dims[0]) * sizeof(std::uint16_t));
        }
        if (picked.empty()) return false;
        if (!split_alloc) {
            image_ = static_cast<std::uint8_t*>(aligned_alloc_bytes(total + CACHE_LINE, CACHE_LINE));
            if (!image_) return false;
            image_bytes_ = total;
            std::memset(image_, 0, total + CACHE_LINE);
        }
        std::size_t off = 0;
        for (const GGUFTensor* tp : picked) {
            const GGUFTensor& t = *tp;
            DeviceTensor d;
            d.name = t.name;
            d.rows = t.dims[1];
            d.cols = t.dims[0];
            const std::size_t cb = ternary_packed_bytes(d.rows, d.cols);
            const std::size_t sb = ternary_scale_count(d.rows, d.cols) * sizeof(std::uint16_t);
            if (split_alloc) {
                d.codes  = static_cast<std::uint8_t*>(aligned_alloc_bytes(cb + CACHE_LINE, CACHE_LINE));
                d.scales = static_cast<std::uint16_t*>(aligned_alloc_bytes(sb + 64, CACHE_LINE));
                if (!d.codes || !d.scales) return false;
            } else {
                d.codes  = image_ + off;
                off += align_up(cb);
                d.scales = reinterpret_cast<std::uint16_t*>(image_ + off);
                off += align_up(sb);
            }
            pack_ternary_panels(static_cast<const BlockPTQ1_0*>(t.data), d.cols / QK_PTQ1_0,
                                d.codes, d.scales, d.rows, d.cols, pool_);
            d.bytes = cb + sb;
            d.split_alloc = split_alloc;
            index_[d.name] = tensors_.size();
            tensors_.push_back(d);
            device_bytes_ += d.bytes;
        }
        return true;
    }

    void close() noexcept {
        for (auto& d : tensors_) {
            if (!d.split_alloc) continue;          // lives inside image_
            aligned_free_bytes(d.codes);
            aligned_free_bytes(d.scales);
        }
        aligned_free_bytes(image_);
        image_ = nullptr;
        image_bytes_ = 0;
        tensors_.clear();
        index_.clear();
        model_.close();
        aligned_free_bytes(act_pool_);   act_pool_ = nullptr;   act_pool_bytes_ = 0;
        delete pool_;
        pool_ = nullptr;
        device_bytes_ = 0;
    }

    // ---- info ------------------------------------------------------------------------------
    const NpuProfile& profile() const noexcept { return profile_; }
    std::size_t device_bytes() const noexcept { return device_bytes_; }
    const std::uint8_t* image() const noexcept { return image_; }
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
        const std::size_t nb = t->cols / QK_PTQ1_0;
        Act128* a = make_acts128(t->cols);
        if (!a) return false;
        quantize_acts128(x, a, t->cols);
        (void)nb;
        gemm_ternary_act128(t->codes, t->scales, a, y, t->rows, t->cols, 1, pool_);
        return true;
    }

    // Same weights, `n_tokens` activations in one pass: y[t * rows + r].
    bool matvec_multi(const std::string& name, const float* const* xs, std::size_t n_tokens,
                      float* y) noexcept {
        const DeviceTensor* t = tensor(name);
        if (!t || n_tokens == 0) return false;
        const std::size_t nb = t->cols / QK_PTQ1_0;
        multi_acts_.assign(n_tokens * nb, Act128{});
        for (std::size_t i = 0; i < n_tokens; ++i)
            quantize_acts128(xs[i], multi_acts_.data() + i * nb, t->cols);
        gemm_ternary_act128(t->codes, t->scales, multi_acts_.data(), y, t->rows, t->cols, n_tokens,
                            pool_, nb);
        return true;
    }

    // Output head. The exact path is the default: npu_head_bench shows that screening only pays
    // at preview steps where its top-1 stops matching the exact head, so it stays opt-in.
    LmHeadResult lm_head(const std::string& name, const float* x, float* logits,
                         const HeadScreenConfig& cfg, bool screened = false) noexcept {
        const DeviceTensor* t = tensor(name);
        LmHeadResult res;
        if (!t) return res;
        const std::size_t nb32 = t->cols / QK8_0;
        if (head_acts_.size() < nb32) {
            head_acts_.assign(nb32, BlockQ8_0{});
            head_sums_.assign(nb32, 0);
        }
        ActQ8 a{head_acts_.data(), head_sums_.data()};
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

    // One decode step's worth of matvecs. `act_for` quantizes the activation for a tensor into the
    // device-provided Act128 buffer (nb entries), `out_for` returns its output.
    //
    // This used to be a single batched command set over ActQ8; the wide activation group
    // (gemm_ternary_act128) then measured faster than the batch it replaced, so the batch is gone
    // and the sweep is a plain series of dispatches -- see TERNARY_REPORT.md section 5.
    template <class ActFn, class OutFn>
    void sweep(ActFn&& act_for, OutFn&& out_for) {
        for (auto& d : tensors_) {
            const std::size_t nb = d.cols / QK_PTQ1_0;
            Act128* a = make_acts128(d.cols);
            if (!a) return;
            act_for(d, a, nb);
            gemm_ternary_act128(d.codes, d.scales, a, out_for(d), d.rows, d.cols, 1, pool_);
        }
    }

    // ---- per-core instances ------------------------------------------------------------------
    //
    // One instance per core instead of one instance with a cooperating pool. Each instance walks
    // every tensor itself over a static row slice, so a decode step costs zero per-tensor barriers;
    // that measured 1.36x lower latency than the grouped pool on 2 cores (npu_topology_bench),
    // because the pool paid a rendezvous 151 times per sweep.
    //
    // The price is a cross-instance exchange between layers: `out_for` writes rows
    // [r0, r1) of its tensor into an instance-local buffer, and after the sweep the engine must
    // merge the slices (2048 floats per layer, not 476 MiB) before the next layer can run. Row
    // ranges are given by slice_rows() so both sides agree.
    static void slice_rows(const DeviceTensor& d, std::size_t slice, std::size_t n_slices,
                           std::size_t& r0, std::size_t& r1) noexcept {
        if (n_slices == 0) { r0 = 0; r1 = 0; return; }
        r0 = d.rows * slice / n_slices;
        r1 = d.rows * (slice + 1) / n_slices;
        if (r1 > d.rows) r1 = d.rows;
        if (r0 > r1) r0 = r1;
    }

    template <class ActFn, class OutFn>
    void sweep_slice(std::size_t slice, std::size_t n_slices, ActFn&& act_for, OutFn&& out_for) {
        for (auto& d : tensors_) {
            std::size_t r0 = 0, r1 = 0;
            slice_rows(d, slice, n_slices, r0, r1);
            if (r1 <= r0) continue;
            const std::size_t nb = d.cols / QK_PTQ1_0;
            Act128* a = make_acts128(d.cols);
            if (!a) return;
            act_for(d, a, nb);
            gemm_ternary_act128(d.codes + r0 * nb * kTernaryPackedBlockBytes, d.scales + r0 * nb,
                                a, out_for(d), r1 - r0, d.cols, 1, nullptr);
        }
    }

    // ---- scheduler dispatch --------------------------------------------------------------
    //
    // Same sweep, handed out as WorkItems to per-core instances. npu_sched_bench measured the
    // atomic-ticket dispatch at 1.45x the cooperating pool (18.7-24.9 ms vs 30.5-31.1 ms) because
    // it both deletes the per-tensor rendezvous and balances tensors of unequal size; a static
    // split of the item list does neither. `slices_per_tensor` controls how finely it may balance.
    //
    // `act_for` runs on the instance's own thread and must fill `nb` Act128 entries from that
    // instance's private buffer, so two cores never touch the same scratch line.
    template <class ActFn, class OutFn>
    void sweep_dispatched(CoreScheduler& sched, std::size_t slices_per_tensor, ActFn&& act_for,
                          OutFn&& out_for) {
        const std::size_t n_inst = sched.instances();
        if (n_inst == 0 || slices_per_tensor == 0) return;
        if (inst_acts_.size() < n_inst) inst_acts_.resize(n_inst);
        for (auto& v : inst_acts_)
            if (v.size() < 64) v.resize(64);            // widest block count in this image

        items_.clear();
        items_.reserve(tensors_.size() * slices_per_tensor);
        for (std::size_t t = 0; t < tensors_.size(); ++t)
            for (std::size_t sl = 0; sl < slices_per_tensor; ++sl)
                items_.push_back(WorkItem{static_cast<std::uint32_t>(t),
                                          static_cast<std::uint32_t>(sl),
                                          static_cast<std::uint32_t>(slices_per_tensor)});

        std::size_t served = 0;
        auto fn = [&](const WorkItem& it, std::size_t who) {
            if (who >= inst_acts_.size()) return;
            auto& d = tensors_[it.tensor];
            const std::size_t nb = d.cols / QK_PTQ1_0;
            if (nb > inst_acts_[who].size()) return;
            const std::size_t r0 = d.rows * it.slice / it.slices;
            const std::size_t r1 = d.rows * (it.slice + 1) / it.slices;
            if (r1 <= r0) return;
            act_for(d, inst_acts_[who].data(), nb);
            gemm_ternary_act128(d.codes + r0 * nb * kTernaryPackedBlockBytes, d.scales + r0 * nb,
                                inst_acts_[who].data(), out_for(d, who), r1 - r0, d.cols, 1,
                                nullptr);
            ++served;
        };
        sched.run(items_.data(), items_.size(), fn);
        last_served_ = served;
    }

    std::size_t last_served() const noexcept { return last_served_; }

    std::size_t sample(float* logits, std::size_t n, const SampleParams& p, Rng& rng) noexcept {
        sample_scratch_.resize(n);
        return sample_top(logits, n, p, rng, sample_scratch_.data());
    }

    NGramDrafter& drafter() noexcept { return drafter_; }

    // Continuous batching over this device: the batcher needs only the measured sweep cost, which
    // npu_batch_bench fits from real sweeps (defaults are that fit on a 2-thread Zen 3 VM).
    ContinuousBatcher make_batcher(std::size_t max_batch, std::size_t prefill_chunk = 64,
                                   SweepCost cost = SweepCost{26.7, 10.5}) const noexcept {
        return ContinuousBatcher(max_batch, prefill_chunk, cost);
    }

    WorkerPool* pool() const noexcept { return pool_; }

private:
    Act128* make_acts128(std::size_t cols) noexcept {
        const std::size_t nb = cols / QK_PTQ1_0;
        if (nb == 0) return nullptr;
        if (act128_scratch_.size() < nb) act128_scratch_.assign(nb, Act128{});
        return act128_scratch_.data();
    }

    GGUFModel    model_;
    WorkerPool*  pool_ = nullptr;
    NpuProfile   profile_{};
    std::vector<DeviceTensor> tensors_;
    std::unordered_map<std::string, std::size_t> index_;
    std::size_t  device_bytes_ = 0;
    std::uint8_t* image_ = nullptr;
    std::size_t   image_bytes_ = 0;

    std::vector<Act128>  act128_scratch_;
    std::vector<Act128>  multi_acts_;
    std::vector<std::vector<Act128>> inst_acts_;   // one per instance, never shared
    std::vector<WorkItem> items_;
    std::size_t last_served_ = 0;
    std::uint8_t* act_pool_ = nullptr;
    std::size_t   act_pool_bytes_ = 0;
    std::vector<BlockQ8_0> head_acts_;
    std::vector<std::int32_t> head_sums_;
    std::vector<float> head_scratch_;
    std::vector<float> sample_scratch_;
    NGramDrafter drafter_{3, 5};
};

} // namespace npu
