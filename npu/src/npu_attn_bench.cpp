// npu_attn_bench -- attention as a device operation, measured where it hurts.
//
// The device already streams weights well (§1-§8). Attention is different: it adds a read of the KV
// cache whose size grows with context, so the thing worth knowing is where the crossover is between
// "the block costs one weight sweep" and "the block costs the cache read".
//
// Two questions:
//   1. CORRECTNESS: does the device block compute the same attention as an independent f32 path
//      built from the same projections? That path re-does RoPE, the GQA head mapping, softmax, the
//      per-head query gate and the block gate in scalar f32, so a mismatch isolates exactly the new
//      code. Projections are shared (they are the shipping kernel, validated in earlier sections).
//   2. COST: per decode step at context 0 / 4k / 16k, split into projections, RoPE, cache append,
//      attention and output projection, for fp16 / int8 / int4 caches, with and without the pool.
//
// usage: npu_attn_bench <model.gguf> [ctx=4096] [rounds=1]

#include "npu_attention.hpp"
#include "npu_device.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace npu;

namespace {

double rel_err(const std::vector<float>& got, const std::vector<float>& ref, double* maxd) {
    double e = 0.0, r = 0.0, m = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double d = static_cast<double>(got[i]) - ref[i];
        e += d * d;
        r += static_cast<double>(ref[i]) * ref[i];
        m = std::max(m, std::fabs(d));
    }
    if (maxd) *maxd = m;
    return r > 0.0 ? std::sqrt(e / r) : 0.0;
}

// Deterministic pseudo-random hidden states with a heavy tail, so the attention scores are not all
// the same and the softmax is exercised.
struct AttnRng {
    std::uint64_t s = 0x9E3779B97F4A7C15ull;
    std::uint32_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return static_cast<std::uint32_t>(s >> 32);
    }
    float unit() { return static_cast<float>(next() & 0xFFFFFF) / 16777216.0f; }
    float gauss() {
        float a = 0.0f;
        for (int i = 0; i < 4; ++i) a += unit();
        return (a - 2.0f) * 1.7320508f;
    }
};

} // namespace

int main(int argc, char** argv) {
    const char* path = argc > 1 ? argv[1] : "/tmp/models/Ternary-Bonsai-2-2B-PTQ1_0.gguf";
    const std::size_t ctx = argc > 2 ? static_cast<std::size_t>(std::strtoull(argv[2], nullptr, 10)) : 4096;
    const int rounds = argc > 3 ? std::atoi(argv[3]) : 1;

    NpuDevice dev;
    if (!dev.open(path, true)) {
        std::fprintf(stderr, "cannot open %s\n", path);
        return 1;
    }
    WorkerPool pool(std::max<std::size_t>(1, dev.profile().workers), true);

    AttnGeometry g;
    std::printf("== attention on the device ==\n");
    std::printf("  geometry  : %zu query heads, %zu KV heads (GQA %zu:1), head_dim %zu, rope %zu @ %.0e\n",
                g.q_heads, g.kv_heads, g.q_heads / g.kv_heads, g.head_dim, g.rope_dims, g.rope_theta);
    std::printf("  cache     : %zu values/token/layer (2+2 heads x %zu), fp16 = %.1f KiB/token/layer\n",
                (g.kv_heads + g.kv_heads) * g.head_dim, g.head_dim,
                2.0 * 2.0 * g.kv_heads * g.head_dim / 1024.0);
    std::printf("  workers   : %zu\n\n", pool.size());

    // ---- 1. correctness against an independent f32 path
    {
        DeviceAttentionBlock blk;
        if (!blk.open(dev, 3, g, KvDtype::F16, KvDtype::F16, 64, &pool)) {
            std::fprintf(stderr, "cannot open attention block 3\n");
            return 1;
        }
        const std::size_t n = 6;              // a few tokens: exercises causal growth of the cache
        std::vector<float> x(g.hidden), y(g.hidden), yref(g.hidden);
        std::vector<float> q, k, v, gate;
        std::vector<std::vector<float>> kk, vv;      // reference's own post-RoPE K/V per token
        AttnRng rng;
        double worst = 0.0, worst_rel = 0.0;
        for (std::size_t t = 0; t < n; ++t) {
            for (std::size_t i = 0; i < g.hidden; ++i) {
                float w = rng.gauss();
                if ((rng.next() % 97u) == 0) w *= 6.0f;
                x[i] = w;
            }
            blk.step(x.data(), y.data());

            // reference: same projections, independent rope / GQA / softmax / gating
            blk.project_qkv(x.data(), q, k, v, gate);
            const std::size_t qstride = g.per_head_gate ? 2 * g.head_dim : g.head_dim;
            DeviceAttentionBlock::rope_scalar(q.data(), g.q_heads, qstride, g.head_dim, g.rope_dims,
                                              g.rope_theta, t);
            DeviceAttentionBlock::rope_scalar(k.data(), g.kv_heads, g.head_dim, g.head_dim, g.rope_dims,
                                              g.rope_theta, t);
            kk.push_back(k);
            vv.push_back(v);

            const float scale = 1.0f / std::sqrt(static_cast<float>(g.head_dim));
            std::vector<float> attn(g.q_heads * g.head_dim, 0.0f), s(kk.size());
            for (std::size_t h = 0; h < g.q_heads; ++h) {
                const std::size_t kh = h * g.kv_heads / g.q_heads;
                for (std::size_t j = 0; j < kk.size(); ++j) {
                    float acc = 0.0f;
                    for (std::size_t d = 0; d < g.head_dim; ++d)
                        acc += q[h * qstride + d] * kk[j][kh * g.head_dim + d];
                    s[j] = acc * scale;
                }
                const float mx = *std::max_element(s.begin(), s.end());
                float sum = 0.0f;
                for (auto& z : s) {
                    z = std::exp(z - mx);
                    sum += z;
                }
                float* oh = attn.data() + h * g.head_dim;
                for (std::size_t j = 0; j < kk.size(); ++j) {
                    const float p = s[j] / sum;
                    for (std::size_t d = 0; d < g.head_dim; ++d) oh[d] += p * vv[j][kh * g.head_dim + d];
                }
                if (g.per_head_gate)
                    for (std::size_t d = 0; d < g.head_dim; ++d)
                        oh[d] *= 1.0f / (1.0f + std::exp(-q[h * qstride + g.head_dim + d]));
            }
            blk.output_proj(attn.data(), gate.data(), yref.data());
            double maxd = 0.0;
            const double rel = rel_err(y, yref, &maxd);
            const double rel_attn = rel_err(blk.last_attn(), attn, nullptr);
            if (t > 0) std::printf("      [attn-only rel err %.4f%%]\n", 100.0 * rel_attn);
            worst = std::max(worst, maxd);
            worst_rel = std::max(worst_rel, rel);
            if (t == 0 || t + 1 == n)
                std::printf("  token %zu/%zu: rel err %.4f%%, max |dy| %.3e\n", t + 1, n, 100.0 * rel,
                            maxd);
        }
        std::printf("  correctness: worst rel err %.4f%%, worst |dy| %.3e over %zu tokens\n\n",
                    100.0 * worst_rel, worst, n);
    }

    // ---- 2. cost: projections vs cache read, by context and cache dtype
    std::printf("%6s %6s %10s %10s %10s %10s %10s %9s %9s\n", "ctx", "dtype", "proj ms", "rope ms",
                "append ms", "attn ms", "out ms", "total ms", "MiB read");
    for (std::size_t depth : {std::size_t(0), std::size_t(4096), ctx}) {
        for (KvDtype d : {KvDtype::F16, KvDtype::I8, KvDtype::I4}) {
            DeviceAttentionBlock blk;
            if (!blk.open(dev, 3, g, d, d, depth + 8, &pool)) return 1;
            AttnRng rng;
            std::vector<float> x(g.hidden), y(g.hidden);
            for (std::size_t i = 0; i < g.hidden; ++i) x[i] = rng.gauss();
            // fill the cache to the requested depth without paying for the projections
            if (depth) {
                std::vector<std::vector<float>> pre;
                std::vector<float> q, k, v, gate;
                for (std::size_t t = 0; t < depth; ++t) {
                    for (std::size_t i = 0; i < g.hidden; ++i) x[i] = rng.gauss();
                    blk.project_qkv(x.data(), q, k, v, gate);
                    DeviceAttentionBlock::rope_scalar(k.data(), g.kv_heads, g.head_dim, g.head_dim,
                                                      g.rope_dims, g.rope_theta, t);
                    blk.cache_mut().append(k.data(), v.data());
                }
                blk.cache_mut().finalize();
            }
            for (std::size_t i = 0; i < g.hidden; ++i) x[i] = rng.gauss();

            const AttnTiming t0 = blk.timing();
            for (int r = 0; r < rounds; ++r) blk.step(x.data(), y.data());
            const AttnTiming t1 = blk.timing();
            const double inv = 1.0 / static_cast<double>(rounds);
            const double total = (t1.total() - t0.total()) * inv;
            std::printf("%6zu %6s %10.2f %10.3f %10.3f %10.2f %10.2f %9.2f %9.1f\n", depth,
                        d == KvDtype::F16 ? "fp16" : d == KvDtype::I8 ? "int8" : "int4",
                        (t1.proj_ms - t0.proj_ms) * inv, (t1.rope_ms - t0.rope_ms) * inv,
                        (t1.cache_ms - t0.cache_ms) * inv, (t1.attn_ms - t0.attn_ms) * inv,
                        (t1.out_ms - t0.out_ms) * inv, total,
                        static_cast<double>(blk.attn_bytes()) / 1048576.0);
        }
    }

    // ---- 3. what one attention step costs relative to a whole-model weight sweep
    {
        const double image_mib = static_cast<double>(dev.device_bytes()) / 1048576.0;
        DeviceAttentionBlock blk;
        if (blk.open(dev, 3, g, KvDtype::I8, KvDtype::I8, 1024, &pool)) {
            AttnRng rng;
            std::vector<float> x(g.hidden), y(g.hidden);
            for (std::size_t i = 0; i < g.hidden; ++i) x[i] = rng.gauss();
            for (int r = 0; r < 16; ++r) blk.step(x.data(), y.data());
            const double per = blk.timing().total() / 16.0;
            std::printf("\n  one attention block, 16 tokens in cache: %.2f ms/step\n", per);
            std::printf("  of which projection+output (weight stream): %.2f ms\n",
                        (blk.timing().proj_ms + blk.timing().out_ms) / 16.0);
            std::printf("  this block streams %.1f MiB of weights; the whole image is %.0f MiB\n",
                        static_cast<double>(blk.weight_bytes()) / 1048576.0, image_mib);
        }
    }
    return 0;
}
