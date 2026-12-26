// npu_sched_bench -- how should a scheduler item hand a sweep to per-core NPU instances?
//
// Same work, three dispatches from npu_sched.hpp (static partition, atomic counter, SPSC ring),
// plus the cooperating-pool baseline for reference. Two item granularities: coarse (one row slice
// per instance per tensor) and fine (eight slices per instance per tensor), because a scheduler can
// only load-balance what it is allowed to split.
//
// usage: npu_sched_bench <model.gguf> [reps=3]

#include "npu_device.hpp"
#include "npu_sched.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace npu;
using Clock = std::chrono::steady_clock;

namespace {

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

float sane_random(std::uint32_t& s) {
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    return static_cast<float>(static_cast<int>(s % 2001u) - 1000) / 1000.0f;
}

constexpr std::size_t kMaxCols = 8192;

} // namespace

int main(int argc, char** argv) {
    const char* path = argc > 1 ? argv[1] : "/tmp/models/Ternary-Bonsai-2-2B-PTQ1_0.gguf";
    const int reps   = argc > 2 ? std::atoi(argv[2]) : 3;

    NpuDevice dev;
    if (!dev.open(path)) { std::fprintf(stderr, "cannot open %s\n", path); return 1; }
    const std::size_t inst = std::max<std::size_t>(1, dev.profile().workers);
    const double mib = static_cast<double>(dev.device_bytes()) / 1048576.0;
    std::printf("== scheduler ==\n  image %.1f MiB, %zu tensors, %zu instances, act path %s\n\n",
                mib, dev.tensors().size(), inst, ternary_act128_isa());

    const std::size_t stride = kMaxCols / QK_PTQ1_0;
    std::vector<float>  x(kMaxCols);
    std::uint32_t seed = 0x5EED1234u;
    for (auto& v : x) v = sane_random(seed);
    std::vector<Act128> acts(stride);
    quantize_acts128(x.data(), acts.data(), kMaxCols);

    const auto& tensors = dev.tensors();

    // ---- build the item list for a given number of slices per tensor
    auto build_items = [&](std::size_t slices_per_tensor) {
        std::vector<WorkItem> items;
        for (std::size_t t = 0; t < tensors.size(); ++t)
            for (std::size_t s = 0; s < slices_per_tensor; ++s)
                items.push_back({static_cast<std::uint32_t>(t), static_cast<std::uint32_t>(s),
                                 static_cast<std::uint32_t>(slices_per_tensor)});
        return items;
    };

    // one output buffer per instance per tensor slice, reused
    std::vector<std::vector<float>> outs(inst * 8);

    auto exec = [&](const std::vector<WorkItem>& items, CoreScheduler& sched) {
        std::vector<std::size_t> counts(inst, 0);
        auto fn = [&](const WorkItem& it, std::size_t who) {
            const DeviceTensor& d = tensors[it.tensor];
            if (who >= outs.size()) return;
            const std::size_t nb = d.cols / QK_PTQ1_0;
            const std::size_t r0 = d.rows * it.slice / it.slices;
            const std::size_t r1 = d.rows * (it.slice + 1) / it.slices;
            if (r1 <= r0) return;
            auto& out = outs[who];
            if (out.size() < r1 - r0) out.resize(r1 - r0);
            gemm_ternary_act128(d.codes + r0 * nb * kTernaryPackedBlockBytes, d.scales + r0 * nb,
                                acts.data(), out.data(), r1 - r0, d.cols, 1, nullptr, stride);
            ++counts[who];
        };
        sched.run(items.data(), items.size(), fn);
        std::size_t total = 0, most = 0, least = SIZE_MAX;
        for (std::size_t c : counts) { total += c; most = std::max(most, c); least = std::min(least, c); }
        return std::make_tuple(total, most, least);
    };

    // ---- reference: the cooperating pool
    WorkerPool pool(inst, true);
    auto pooled = [&] {
        double best = 1e30;
        for (int r = 0; r < reps; ++r) {
            const Clock::time_point t0 = Clock::now();
            for (const auto& d : tensors) {
                if (outs[0].size() < d.rows) outs[0].resize(d.rows);
                gemm_ternary_act128(d.codes, d.scales, acts.data(), outs[0].data(), d.rows, d.cols,
                                    1, &pool, stride);
            }
            best = std::min(best, ms_since(t0));
        }
        return best;
    };

    const double base = pooled();
    std::printf("%-28s %9s %9s %11s %s\n", "dispatch", "ms/sweep", "tok/s", "GB/s", "items/inst");
    std::printf("%-28s %9.2f %9.2f %11.2f %s\n", "cooperating pool (baseline)", base, 1e3 / base,
                mib / (base / 1e3) / 1e3, "151 barriers");

    for (std::size_t slices_per_inst : {std::size_t(1), std::size_t(8)}) {
        const std::size_t slices = slices_per_inst * inst;
        const std::vector<WorkItem> items = build_items(slices);
        for (CoreScheduler::Mode mode :
             {CoreScheduler::Mode::Static, CoreScheduler::Mode::Counter, CoreScheduler::Mode::Ring}) {
            CoreScheduler sched(inst, mode);
            double best = 1e30;
            std::size_t total = 0, most = 0, least = 0;
            for (int r = 0; r < reps; ++r) {
                const Clock::time_point t0 = Clock::now();
                std::tie(total, most, least) = exec(items, sched);
                best = std::min(best, ms_since(t0));
            }
            char label[64];
            std::snprintf(label, sizeof(label), "%s, %zux slices", sched.mode_name(), slices_per_inst);
            char spread[48];
            std::snprintf(spread, sizeof(spread), "%zu items, %zu/%zu per inst%s", total, least, most,
                          sched.spins() ? " (ring spins)" : "");
            std::printf("%-28s %9.2f %9.2f %11.2f %s\n", label, best, 1e3 / best,
                        mib / (best / 1e3) / 1e3, spread);
        }
    }

    std::printf("\nnote: every shape streams the same %.1f MiB; only the dispatch changes.\n", mib);
    std::printf("      ring spins = times the producer or a consumer found the queue empty/full.\n");
    return 0;
}
