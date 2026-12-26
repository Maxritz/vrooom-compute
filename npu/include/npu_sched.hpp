#pragma once
// CoreScheduler -- a dispatch item that hands work to per-core NPU instances.
//
// The topology measurement (npu_topology_bench) said the win in "one instance per core" is deleted
// synchronisation, not added compute: a sweep through a cooperating pool pays 151 rendezvous, while
// instances that own their work outright pay none. This is the scheduler that makes the second shape
// practical, and it offers the three dispatches that decision actually needs:
//
//   Static   item k of n goes to instance k * N / n. Zero traffic between cores, zero atomics.
//            Best when the items are equal-sized, which tensor row slices mostly are.
//   Counter  one atomic fetch_add per item. Load-balances unequal items, costs one contended
//            cache line per item -- the classic "scheduler item" in its cheapest form.
//   Ring     the caller is a scheduler thread pushing CommandPackets into a per-instance SPSC
//            ring (npu_ring.hpp, the Glint/VROOOM shape). Highest latency per item, but it
//            decouples the producer from the cores, which is what you want when the item stream
//            comes from somewhere slower than the cores (a decoder, a disk, another device).
//
// All three are measured in npu_sched_bench so the choice is made with numbers, not taste.

#include "npu_platform.hpp"
#include "npu_ring.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <thread>
#include <vector>

namespace npu {

struct WorkItem {
    std::uint32_t tensor = 0;    // index into the device's tensor list
    std::uint32_t slice  = 0;    // which row slice of that tensor
    std::uint32_t slices = 1;    // how many slices it is divided into
};

class CoreScheduler {
public:
    enum class Mode { Static, Counter, Ring };

    CoreScheduler(std::size_t instances, Mode mode) : n_(instances ? instances : 1), mode_(mode) {
        if (mode_ == Mode::Ring) {
            rings_.reserve(n_);
            for (std::size_t i = 0; i < n_; ++i) rings_.emplace_back(new CommandRing());
        }
    }

    std::size_t instances() const noexcept { return n_; }
    Mode mode() const noexcept { return mode_; }
    std::uint64_t spins() const noexcept { return spins_.load(std::memory_order_relaxed); }
    const char* mode_name() const noexcept {
        return mode_ == Mode::Static ? "static" : mode_ == Mode::Counter ? "counter" : "ring";
    }

    // fn(item, instance_index) -- runs on the instance's own thread, pinned to its core.
    template <class Fn>
    void run(const WorkItem* items, std::size_t n_items, Fn&& fn) {
        if (n_items == 0) return;
        spins_.store(0, std::memory_order_relaxed);
        next_.store(0, std::memory_order_relaxed);   // one ticket counter per dispatch

        if (mode_ == Mode::Ring) {
            run_ring(items, n_items, fn);
            return;
        }

        std::vector<std::thread> ts;
        ts.reserve(n_);
        for (std::size_t i = 0; i < n_; ++i) {
            ts.emplace_back([&, i] {
                pin_current_thread_to_cpu(i);
                if (mode_ == Mode::Static) {
                    const std::size_t a = n_items * i / n_, b = n_items * (i + 1) / n_;
                    for (std::size_t k = a; k < b; ++k) fn(items[k], i);
                } else {
                    for (;;) {
                        const std::size_t k = next_.fetch_add(1, std::memory_order_relaxed);
                        if (k >= n_items) break;
                        fn(items[k], i);
                    }
                }
            });
        }
        for (auto& t : ts) t.join();
    }

private:
    template <class Fn>
    void run_ring(const WorkItem* items, std::size_t n_items, Fn&& fn) {
        std::vector<std::thread> ts;
        ts.reserve(n_);
        for (std::size_t i = 0; i < n_; ++i) {
            ts.emplace_back([&, i] {
                pin_current_thread_to_cpu(i);
                CommandPacket pkt;
                for (;;) {
                    if (rings_[i]->try_pop(pkt)) {
                        if (pkt.op == OpCode::Nop) return;
                        const std::size_t k = pkt.m;
                        fn(items[k], i);
                    } else {
                        spins_.fetch_add(1, std::memory_order_relaxed);
                        cpu_pause();
                    }
                }
            });
        }
        // the caller is the scheduler thread: round-robin, never overtake a full ring
        for (std::size_t k = 0; k < n_items; ++k) {
            const std::size_t i = k % n_;
            CommandPacket pkt;
            pkt.op = OpCode::GemvQ8_0;
            pkt.m  = static_cast<std::uint32_t>(k);
            pkt.fence_val = k;
            for (;;) {
                if (rings_[i]->try_push(pkt)) break;
                spins_.fetch_add(1, std::memory_order_relaxed);
                cpu_pause();
            }
        }
        for (std::size_t i = 0; i < n_; ++i) {
            CommandPacket stop;
            stop.op = OpCode::Nop;
            for (;;) {
                if (rings_[i]->try_push(stop)) break;
                cpu_pause();
            }
        }
        for (auto& t : ts) t.join();
    }

    std::size_t n_;
    Mode        mode_;
    std::atomic<std::size_t>   next_{0};
    std::atomic<std::uint64_t> spins_{0};
    std::vector<std::unique_ptr<CommandRing>> rings_;   // only allocated in Ring mode
};

} // namespace npu
