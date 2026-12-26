#pragma once
// Voodoo SLI / Wildcat ParaScale worker pool with 64 KiB private LDS scratchpad per worker.
// Supports Windows 11 and Linux thread pinning for CCD-aware execution.

#include "npu_platform.hpp"
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace npu {

struct alignas(CACHE_LINE) WorkerContext {
    std::size_t worker_id = 0;
    std::uint8_t* lds = nullptr; // 64 KiB private scratchpad (Matrox WRAM / VROOOM LDS)
    std::size_t lds_bytes = WORKER_LDS_BYTES;
};

class WorkerPool {
public:
    using TaskFn = std::function<void(std::size_t begin, std::size_t end, WorkerContext& ctx)>;

    explicit WorkerPool(std::size_t num_threads = 0, bool pin_threads = false)
        : pin_threads_(pin_threads) {
        if (num_threads == 0) {
            const unsigned hw = std::thread::hardware_concurrency();
            num_threads = hw > 0 ? static_cast<std::size_t>(hw) : 1;
        }
        contexts_.resize(num_threads);
        for (std::size_t i = 0; i < num_threads; ++i) {
            contexts_[i].worker_id = i;
            contexts_[i].lds = static_cast<std::uint8_t*>(
                aligned_alloc_bytes(WORKER_LDS_BYTES, CACHE_LINE));
            contexts_[i].lds_bytes = WORKER_LDS_BYTES;
        }
        // Spawn num_threads - 1 background workers; calling thread participates as worker 0.
        workers_.reserve(num_threads > 0 ? num_threads - 1 : 0);
        for (std::size_t i = 1; i < num_threads; ++i) {
            workers_.emplace_back([this, i]() { worker_loop(i); });
        }
        if (pin_threads_) {
            pin_current_thread_to_cpu(0);
        }
    }

    ~WorkerPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++epoch_;
        }
        cv_start_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
        for (auto& ctx : contexts_) {
            aligned_free_bytes(ctx.lds);
            ctx.lds = nullptr;
        }
    }

    WorkerPool(const WorkerPool&) = delete;
    WorkerPool& operator=(const WorkerPool&) = delete;

    std::size_t size() const noexcept { return contexts_.size(); }
    WorkerContext& context(std::size_t id) noexcept { return contexts_[id]; }

    // Dispatch [0, total_items) in contiguous chunks across workers (low false sharing).
    void parallel_for(std::size_t total_items, const TaskFn& fn) {
        if (total_items == 0) return;
        const std::size_t n = contexts_.size();
        if (n <= 1 || total_items <= 1) {
            fn(0, total_items, contexts_[0]);
            return;
        }

        const std::size_t active = total_items < n ? total_items : n;
        const std::size_t chunk = (total_items + active - 1) / active;

        {
            std::lock_guard<std::mutex> lk(mu_);
            current_fn_ = &fn;
            total_items_ = total_items;
            chunk_size_ = chunk;
            remaining_.store(static_cast<int>(active - 1), std::memory_order_release);
            active_workers_ = active;
            ++epoch_;
        }
        cv_start_.notify_all();

        // Calling thread executes worker 0's slice immediately.
        const std::size_t end0 = chunk < total_items ? chunk : total_items;
        fn(0, end0, contexts_[0]);

        // Wait for remaining workers (spin briefly, then sleep on CV).
        int spins = 0;
        while (remaining_.load(std::memory_order_acquire) > 0) {
            if (++spins < 1024) {
                cpu_pause();
            } else {
                std::unique_lock<std::mutex> lk(mu_);
                cv_done_.wait(lk, [this]() {
                    return remaining_.load(std::memory_order_acquire) == 0;
                });
            }
        }
        current_fn_ = nullptr;
    }

private:
    void worker_loop(std::size_t worker_id) {
        if (pin_threads_) {
            pin_current_thread_to_cpu(worker_id);
        }
        std::uint64_t seen_epoch = 0;
        for (;;) {
            const TaskFn* fn = nullptr;
            std::size_t begin = 0;
            std::size_t end = 0;
            bool run = false;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_start_.wait(lk, [&]() { return stop_ || epoch_ != seen_epoch; });
                if (stop_) return;
                seen_epoch = epoch_;
                if (worker_id < active_workers_ && current_fn_) {
                    fn = current_fn_;
                    begin = worker_id * chunk_size_;
                    end = begin + chunk_size_;
                    if (end > total_items_) end = total_items_;
                    run = (begin < end);
                }
            }
            if (run && fn) {
                (*fn)(begin, end, contexts_[worker_id]);
            }
            if (worker_id < active_workers_) {
                if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    std::lock_guard<std::mutex> lk(mu_);
                    cv_done_.notify_one();
                }
            }
        }
    }

    bool pin_threads_ = false;
    std::vector<WorkerContext> contexts_;
    std::vector<std::thread> workers_;

    std::mutex mu_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    bool stop_ = false;
    std::uint64_t epoch_ = 0;
    const TaskFn* current_fn_ = nullptr;
    std::size_t total_items_ = 0;
    std::size_t chunk_size_ = 0;
    std::size_t active_workers_ = 0;
    alignas(CACHE_LINE) std::atomic<int> remaining_{0};
};

} // namespace npu
