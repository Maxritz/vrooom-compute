// npu_ternary_bench -- the Virtual NPU against real ternary weights.
//
// Loads the same .gguf the CPU engine uses, converts every PTQ1_0 tensor into the NPU's
// bit-plane code layout exactly once (the driver's "load" phase), then:
//
//   1. proves the packed kernel is the same function as a scalar reference decode,
//   2. times one full sweep of every ternary tensor in the model -- which is what one
//      decode step costs, since every weight is touched once per token,
//   3. reports achieved bytes/s, the number that actually decides tokens/s.
//
// The CPU reference for the comparison is llama.cpp's own PTQ1_0 matvec on the same file.

#include "npu_gguf.hpp"
#include "npu_kernels.hpp"
#include "npu_platform.hpp"
#include "npu_pool.hpp"
#include "npu_ternary.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using namespace npu;
using Clock = std::chrono::steady_clock;

namespace {

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

struct Packed {
    const GGUFTensor* t = nullptr;
    std::uint8_t*  codes  = nullptr;
    std::uint16_t* scales = nullptr;
    std::size_t    rows = 0, cols = 0;
    double         pack_ms = 0.0;
};

void fill_random(float* x, std::size_t n, std::uint32_t seed) {
    std::uint32_t s = seed ? seed : 1u;
    for (std::size_t i = 0; i < n; ++i) {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;                 // xorshift32
        x[i] = (static_cast<float>(s & 0xFFFFu) / 32768.0f) - 1.0f;
    }
}

double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

} // namespace

int main(int argc, char** argv) {
    const char* model_path = argc > 1 ? argv[1] : "/tmp/models/Ternary-Bonsai-2-2B-PTQ1_0.gguf";

    GGUFModel model;
    if (!model.open(model_path)) {
        std::fprintf(stderr, "cannot open %s\n", model_path);
        return 1;
    }

    const std::string arch = model.meta_str("general.architecture");
    const std::string name = model.meta_str("general.name");
    std::printf("== Virtual NPU :: ternary (PTQ1_0) path ==\n");
    std::printf("model      : %s  [%s]\n", name.c_str(), arch.c_str());
    std::printf("file       : %s (%.1f MiB, GGUF v%u)\n", model_path,
                static_cast<double>(model.file_size()) / 1048576.0, model.version());
    std::printf("threads    : %u available (1 wave = 8 rows)\n", std::thread::hardware_concurrency());

    // ---- collect every ternary tensor in the model
    std::vector<const GGUFTensor*> ternary;
    std::size_t weight_bytes = 0, param_count = 0;
    for (const auto& t : model.tensors()) {
        if (t.type != GGMLType::PTQ1_0 || t.dims.size() != 2) continue;
        ternary.push_back(&t);
        weight_bytes += ggml_row_bytes(t.type, t.dims[0]) * t.dims[1];
        param_count  += t.dims[0] * t.dims[1];
    }
    std::printf("ternary     : %zu tensors, %.2f G weights, %.1f MiB on disk (%.2f bpw)\n",
                ternary.size(), static_cast<double>(param_count) / 1e9,
                static_cast<double>(weight_bytes) / 1048576.0,
                static_cast<double>(weight_bytes) * 8.0 / static_cast<double>(param_count));
    if (ternary.empty()) {
        std::fprintf(stderr, "no PTQ1_0 tensors in this file\n");
        return 1;
    }

    // ---- speaker values (the shapes that dominate decode)
    for (const char* want : {"blk.0.ffn_up.weight", "blk.0.ffn_down.weight",
                             "blk.0.attn_qkv.weight", "token_embd.weight"}) {
        if (const GGUFTensor* t = model.tensor(want)) {
            std::printf("  %-24s %6llu x %-6llu %s  %.1f MiB\n", want,
                        static_cast<unsigned long long>(t->dims[1]),
                        static_cast<unsigned long long>(t->dims[0]),
                        ggml_type_name(t->type),
                        static_cast<double>(ggml_row_bytes(t->type, t->dims[0]) * t->dims[1]) / 1048576.0);
        }
    }

    // =====================================================================
    // 1. correctness: packed bit-plane kernel vs scalar reference decode
    // =====================================================================
    std::printf("\n-- correctness (packed kernel vs scalar PTQ1_0 reference) --\n");
    bool all_ok = true;
    for (const char* want : {"blk.0.ffn_up.weight", "blk.3.ffn_down.weight", "token_embd.weight"}) {
        const GGUFTensor* t = model.tensor(want);
        if (!t || t->type != GGMLType::PTQ1_0) continue;
        const std::size_t rows = t->dims[1], cols = t->dims[0];
        const std::size_t check_rows = std::min<std::size_t>(rows, 64);

        std::vector<std::uint8_t>  codes(ternary_packed_bytes(rows, cols));
        std::vector<std::uint16_t> scales(ternary_scale_count(rows, cols));
        pack_ternary_panels(static_cast<const BlockPTQ1_0*>(t->data), cols / QK_PTQ1_0,
                            codes.data(), scales.data(), rows, cols, nullptr);

        std::vector<float> x(cols), y(check_rows), yref(check_rows), yexact(check_rows);
        fill_random(x.data(), cols, 12345u);
        std::vector<BlockQ8_0> act_blocks(cols / QK8_0);
        std::vector<std::int32_t> act_sums(cols / QK8_0);
        ActQ8 acts{act_blocks.data(), act_sums.data()};
        quantize_acts(x.data(), acts, cols);

        gemv_ternary(codes.data(), scales.data(), acts, y.data(), check_rows, cols, nullptr);
        gemv_ternary_ref(static_cast<const BlockPTQ1_0*>(t->data), x.data(), yref.data(), check_rows, cols);
        // Same weights, but the activation as the kernel sees it: if the packed bit-plane
        // layout is right this matches to float rounding, so it is the layout test.
        std::vector<float> xq(cols);
        for (std::size_t b = 0; b < cols / QK8_0; ++b)
            for (std::size_t i = 0; i < QK8_0; ++i)
                xq[b * QK8_0 + i] = act_blocks[b].scale * static_cast<float>(act_blocks[b].qs[i]);
        gemv_ternary_ref(static_cast<const BlockPTQ1_0*>(t->data), xq.data(), yexact.data(), check_rows, cols);

        double l2 = 0.0, l2x = 0.0, n2 = 0.0;
        double max_ex = 0.0;
        for (std::size_t r = 0; r < check_rows; ++r) {
            max_ex = std::max(max_ex, std::fabs(static_cast<double>(y[r]) - yexact[r]));
            l2  += static_cast<double>(y[r] - yexact[r]) * (y[r] - yexact[r]);
            l2x += static_cast<double>(y[r] - yref[r])  * (y[r] - yref[r]);
            n2  += static_cast<double>(yref[r]) * yref[r];
        }
        const bool ok = max_ex < 1e-3;                       // layout identity
        all_ok = all_ok && ok;
        std::printf("  %-22s rows %zu/%zu  layout max|diff| %.2e (identity)  "
                    "q8 quantisation rel.L2 %.2e  %s\n",
                    want, check_rows, rows, max_ex, std::sqrt(l2x / std::max(1e-30, n2)),
                    ok ? "ok" : "MISMATCH");
    }

    // =====================================================================
    // 2. pack every ternary tensor (the load-time layout conversion)
    // =====================================================================
    std::printf("\n-- load: converting the model to the NPU layout --\n");
    std::vector<Packed> packed;
    packed.reserve(ternary.size());
    std::size_t device_bytes = 0;
    const Clock::time_point pack_t0 = Clock::now();
    for (const GGUFTensor* t : ternary) {
        Packed p;
        p.t = t;
        p.rows = t->dims[1];
        p.cols = t->dims[0];
        const std::size_t cb = ternary_packed_bytes(p.rows, p.cols);
        const std::size_t sb = ternary_scale_count(p.rows, p.cols) * sizeof(std::uint16_t);
        p.codes  = static_cast<std::uint8_t*>(aligned_alloc_bytes(cb + 64, CACHE_LINE));
        p.scales = static_cast<std::uint16_t*>(aligned_alloc_bytes(sb + 64, CACHE_LINE));
        if (!p.codes || !p.scales) {
            std::fprintf(stderr, "out of memory at %s\n", t->name.c_str());
            return 1;
        }
        const Clock::time_point t0 = Clock::now();
        pack_ternary_panels(static_cast<const BlockPTQ1_0*>(t->data), p.cols / QK_PTQ1_0,
                            p.codes, p.scales, p.rows, p.cols, nullptr);
        p.pack_ms = ms_since(t0);
        device_bytes += cb + sb;
        packed.push_back(p);
    }
    const double total_pack_ms = ms_since(pack_t0);
    std::printf("  packed %zu tensors: %.1f MiB of device codes+scales (%.2f bpw), %.0f ms one-shot\n",
                packed.size(), static_cast<double>(device_bytes) / 1048576.0,
                static_cast<double>(device_bytes) * 8.0 / static_cast<double>(param_count),
                total_pack_ms);

    // =====================================================================
    // 3. one full sweep of the weights = one decode step
    // =====================================================================
    // A decode step reads every weight exactly once, so the sweep time is the decode time
    // (plus attention/SSM state work, which is small next to 400 MiB of weights).
    std::printf("\n-- one full weight sweep per token (%zu tensors) --\n", packed.size());

    const std::size_t max_cols = 8192;
    std::vector<float> x(max_cols);
    std::vector<float> ybuf(1024);
    std::vector<BlockQ8_0> act_blocks(max_cols / QK8_0);
    std::vector<std::int32_t> act_sums(max_cols / QK8_0);
    ActQ8 acts{act_blocks.data(), act_sums.data()};

    for (int n_threads : {1, 2}) {
        WorkerPool pool(static_cast<std::size_t>(n_threads), true);
        const int reps = n_threads == 1 ? 3 : 5;
        std::vector<double> sweep_ms;
        sweep_ms.reserve(static_cast<std::size_t>(reps));

        for (int rep = 0; rep < reps + 1; ++rep) {          // +1 warm-up, discarded
            for (auto& p : packed) {
                fill_random(x.data(), p.cols, 9973u + static_cast<std::uint32_t>(rep));
                quantize_acts(x.data(), acts, p.cols);
                if (ybuf.size() < p.rows) ybuf.resize(p.rows);
            }
            std::vector<TernaryJob> jobs;
            jobs.reserve(packed.size());
            for (auto& p : packed)
                jobs.push_back(TernaryJob{p.codes, p.scales, &acts, ybuf.data(), p.rows, p.cols});
            const Clock::time_point t0 = Clock::now();
            gemv_ternary_batch(jobs.data(), jobs.size(), pool.size() > 1 ? &pool : nullptr);
            const double ms = ms_since(t0);
            if (rep > 0) sweep_ms.push_back(ms);
        }

        const double sweep = median(sweep_ms);
        const double bytes = static_cast<double>(device_bytes);
        const double gbs   = bytes / (sweep * 1e6);
        const double tps   = 1000.0 / sweep;
        std::printf("  threads %d : sweep %.2f ms  ->  %.2f GB/s  ->  %.1f tok/s (projected)\n",
                    n_threads, sweep, gbs, tps);
    }

    // =====================================================================
    // 3b. the same batch, but dispatching every matvec separately (what a naive
    //     engine does): shows what the batched command set is worth on this machine.
    // =====================================================================
    {
        WorkerPool pool(2, true);
        std::vector<double> times;
        for (int rep = 0; rep < 4; ++rep) {
            const Clock::time_point t0 = Clock::now();
            for (auto& p : packed) gemv_ternary(p.codes, p.scales, acts, ybuf.data(), p.rows, p.cols, &pool);
            if (rep > 0) times.push_back(ms_since(t0));
        }
        const double ms = median(times);
        std::printf("  threads 2 : sweep %.2f ms  ->  %.2f GB/s  ->  %.1f tok/s  (one dispatch per tensor)\n",
                    ms, static_cast<double>(device_bytes) / (ms * 1e6), 1000.0 / ms);
    }

    // =====================================================================
    // 4. per-shape detail for the biggest tensors
    // =====================================================================
    std::printf("\n-- per-tensor hot shapes (2 threads) --\n");
    {
        WorkerPool pool(2, true);
        for (const char* want : {"blk.0.ffn_up.weight", "blk.0.ffn_down.weight",
                                 "blk.0.attn_qkv.weight", "token_embd.weight"}) {
            const Packed* hit = nullptr;
            for (const auto& p : packed) if (p.t->name == want) { hit = &p; break; }
            if (!hit) continue;
            fill_random(x.data(), hit->cols, 4242u);
            quantize_acts(x.data(), acts, hit->cols);
            if (ybuf.size() < hit->rows) ybuf.resize(hit->rows);
            for (int w = 0; w < 3; ++w)
                gemv_ternary(hit->codes, hit->scales, acts, ybuf.data(), hit->rows, hit->cols, &pool);
            std::vector<double> times;
            for (int r = 0; r < 9; ++r) {
                const Clock::time_point t0 = Clock::now();
                gemv_ternary(hit->codes, hit->scales, acts, ybuf.data(), hit->rows, hit->cols, &pool);
                times.push_back(ms_since(t0));
            }
            const double ms = median(times);
            const double bytes = static_cast<double>(ternary_packed_bytes(hit->rows, hit->cols)
                                                     + ternary_scale_count(hit->rows, hit->cols) * 2);
            std::printf("  %-22s %6zu x %-6zu  %7.3f ms  %6.2f GB/s\n",
                        want, hit->rows, hit->cols, ms, bytes / (ms * 1e6));
        }
    }

    for (auto& p : packed) { aligned_free_bytes(p.codes); aligned_free_bytes(p.scales); }

    std::printf("\n%s\n", all_ok ? "PACKED PATH == REFERENCE (within q8 quantization order)"
                                 : "PACKED PATH MISMATCH");
    return all_ok ? 0 : 2;
}
