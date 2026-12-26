// npu_kv_bench -- how small can the KV cache get, and what does that compression cost?
//
// Arithmetic first, since it sets everything else. This model's attention layers are 8 heads of
// 256, so one token is 2 (K and V) x 8 x 256 x 2 B = 8 KiB per layer in fp16, and there are 6
// attention layers among the 24 blocks: ~48 KiB per token. At the model's own 262144-token context
// that is 12 GiB of cache against 476 MiB of weights -- 25x the model. That is the reason long
// context does not happen on a 4 GiB box, and the reason the literature in this space is about the
// cache rather than the matvec.
//
// Real K/V, from the real attention block. Blocks 3,7,11,15,19,23 are the attention layers and they
// have separate `attn_k` (512x2048 = 2 heads x 256) and `attn_v` (512x2048) projections; the fused
// 2048x6144 `attn_qkv` in block 0 belongs to a gated delta-net block whose SSM state does not grow
// with context. Sizing a KV cache from that fused tensor overstates it by 4x.
//
// Two questions, deliberately kept apart:
//   1. QUALITY -- how far does a compressed or evicted cache move the attention output, against an
//      exact f32 full-length reference? Reported in two regimes, because the answer differs:
//      i.i.d. hidden states make attention diffuse (nothing is important, so dropping anything
//      hurts), while correlated states with a recurring salient token make it peaked, which is the
//      regime real text is in and the regime eviction papers assume.
//   2. COST -- bytes actually read and time per decode step at 4k / 16k / 64k.
//
// usage: npu_kv_bench <model.gguf> [warmup_queries=8]

#include "npu_device.hpp"
#include "npu_gguf.hpp"
#include "npu_kvcache.hpp"
#include "npu_ternary.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace npu;
using Clock = std::chrono::steady_clock;

namespace {

constexpr std::size_t CTX = 8192;      // quality context
constexpr std::size_t KV_HEADS = 2, Q_HEADS = 8, HEAD_DIM = 256;   // metadata, not a guess
constexpr std::size_t Q_STRIDE = 2 * HEAD_DIM;                     // attn_q carries [q | gate] per head
constexpr double ATTN_LAYERS = 6;      // 24 blocks, the rest are gated delta-net

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

struct KvRng {
    std::uint64_t s = 0x2545F4914F6CDD1Du;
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

// one row range of the fused ternary q|k|v projection
struct Projector {
    const std::uint8_t* codes = nullptr;
    const std::uint16_t* scales = nullptr;
    std::size_t row0 = 0, rows = 0, cols = 0, nb = 0;

    void apply(const float* x, float* y) const {
        std::vector<BlockQ8_0> ab(cols / 32);
        std::vector<std::int32_t> as(cols / 32);
        ActQ8 act{ab.data(), as.data()};
        quantize_acts(x, act, cols);
        gemv_ternary_rows(codes + row0 * nb * kTernaryPackedBlockBytes, scales + row0 * nb, act, y,
                          0, rows, cols);
    }
};

double rel_err(const std::vector<float>& got, const std::vector<float>& ref, double* maxd) {
    double e = 0.0, r = 0.0, m = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double d = static_cast<double>(got[i] - ref[i]);
        e += d * d;
        r += static_cast<double>(ref[i]) * ref[i];
        m = std::max(m, std::fabs(d));
    }
    if (maxd) *maxd = m;
    return r > 0.0 ? std::sqrt(e / r) : 0.0;
}

void exact_attention(const std::vector<float>& K, const std::vector<float>& V, std::size_t n_tok,
                     const float* q, std::vector<float>& out) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(HEAD_DIM));
    std::vector<float> s(n_tok);
    for (std::size_t h = 0; h < Q_HEADS; ++h) {
        const std::size_t kh = h * KV_HEADS / Q_HEADS;         // GQA: four q heads per KV head
        const float* qh = q + h * HEAD_DIM;
        for (std::size_t t = 0; t < n_tok; ++t) {
            const float* kk = &K[t * KV_HEADS * HEAD_DIM + kh * HEAD_DIM];
            float acc = 0.0f;
            for (std::size_t d = 0; d < HEAD_DIM; ++d) acc += qh[d] * kk[d];
            s[t] = acc * scale;
        }
        const float mx = *std::max_element(s.begin(), s.end());
        float sum = 0.0f;
        for (auto& v : s) {
            v = std::exp(v - mx);
            sum += v;
        }
        float* oh = out.data() + h * HEAD_DIM;
        std::fill(oh, oh + HEAD_DIM, 0.0f);
        for (std::size_t t = 0; t < n_tok; ++t) {
            const float p = s[t] / sum;
            const float* vv = &V[t * KV_HEADS * HEAD_DIM + kh * HEAD_DIM];
            for (std::size_t d = 0; d < HEAD_DIM; ++d) oh[d] += p * vv[d];
        }
    }
}

struct QualityRow {
    const char* name;
    KvDtype k, v;
    bool center;
};

void quality_report(const char* label, const std::vector<float>& K, const std::vector<float>& V,
                    const float* q, int warmup) {
    std::printf("\n---- QUALITY: %s ----\n", label);
    std::vector<float> ref(Q_HEADS * HEAD_DIM), got(Q_HEADS * HEAD_DIM);
    exact_attention(K, V, CTX, q, ref);
    double ref_sq = 0.0;
    for (float f : ref) ref_sq += static_cast<double>(f) * f;
    const double ref_rms = std::sqrt(ref_sq / static_cast<double>(ref.size()));
    std::printf("reference output rms = %.4f -- relative error is harsh where this is small,\n"
                "because the attention average nearly cancels; read it next to max |dy|.\n", ref_rms);

    // centered = quantise (value - per-channel mean); symmetric = quantise the value as it is.
    // The Bonsai authors' KV-CACHE.md recommends centering for 4-bit, so both are measured.
    const QualityRow rows[] = {
        {"fp16 K / fp16 V (baseline)", KvDtype::F16, KvDtype::F16, false},
        {"int8 K / int8 V, centered", KvDtype::I8, KvDtype::I8, true},
        {"int8 K / int8 V, symmetric", KvDtype::I8, KvDtype::I8, false},
        {"int4 K / int8 V, centered", KvDtype::I4, KvDtype::I8, true},
        {"int4 K / int8 V, symmetric", KvDtype::I4, KvDtype::I8, false},
        {"int8 K / int4 V, centered", KvDtype::I8, KvDtype::I4, true},
        {"int4 K / int4 V, centered", KvDtype::I4, KvDtype::I4, true},
        {"int4 K / int4 V, symmetric", KvDtype::I4, KvDtype::I4, false},
    };
    std::printf("%-36s %10s %11s %14s %8s\n", "cache", "rel err", "max |dy|", "B/token/layer",
                "vs f32");
    std::printf("%-36s %10s %11s %14.0f %8s\n", "exact f32 (reference)", "-", "-",
                2.0 * KV_HEADS * HEAD_DIM * 4.0, "8.0x");
    for (const QualityRow& r : rows) {
        PagedKvCache c;
        if (!c.init(static_cast<std::uint32_t>(KV_HEADS), static_cast<std::uint32_t>(HEAD_DIM), r.k,
                    r.v, CTX, r.center, static_cast<std::uint32_t>(Q_HEADS)))
            return;
        for (std::size_t t = 0; t < CTX; ++t)
            c.append(&K[t * KV_HEADS * HEAD_DIM], &V[t * KV_HEADS * HEAD_DIM]);
        c.attention(q, got.data());
        double maxd = 0.0;
        const double err = rel_err(got, ref, &maxd);
        const double bp = 2.0 * KV_HEADS * HEAD_DIM * (0.5 * kv_bytes_per_value(r.k) +
                                                       0.5 * kv_bytes_per_value(r.v));
        std::printf("%-36s %9.3f%% %11.4f %14.0f %7.2fx\n", r.name, 100.0 * err, maxd, bp,
                    (2.0 * KV_HEADS * HEAD_DIM * 2.0) / bp);
    }

    // Eviction, done the way H2O does it: run the warmup queries through the *full* cache and
    // accumulate the exact per-head attention weights each token received, keep the heavy hitters,
    // then measure. The cache tracks those weights itself, so nothing here is a proxy.
    std::printf("\n%-24s %5s %10s %11s %7s %9s %9s\n", "eviction", "keep", "rel err", "max |dy|",
                "kept", "MiB/1lyr", "bits/tok");
    KvRng erng;
    for (double keep : {1.0, 0.75, 0.5, 0.25}) {
        PagedKvCache c;
        if (!c.init(static_cast<std::uint32_t>(KV_HEADS), static_cast<std::uint32_t>(HEAD_DIM),
                    KvDtype::I8, KvDtype::I8, CTX, false, static_cast<std::uint32_t>(Q_HEADS)))
            return;
        for (std::size_t t = 0; t < CTX; ++t)
            c.append(&K[t * KV_HEADS * HEAD_DIM], &V[t * KV_HEADS * HEAD_DIM]);
        std::vector<float> acc(CTX, 0.0f), scratch(Q_HEADS * HEAD_DIM), wq(Q_HEADS * HEAD_DIM);
        for (int wi = 0; wi < warmup; ++wi) {
            for (std::size_t i = 0; i < wq.size(); ++i) wq[i] = q[i] * (0.6f + 0.8f * erng.unit());
            c.attention(wq.data(), scratch.data());
            const std::vector<float>& lw = c.last_weights();
            for (std::size_t t = 0; t < lw.size(); ++t) acc[t] += lw[t];
        }
        c.accumulate_importance(acc);
        c.evict_to(static_cast<std::size_t>(static_cast<double>(CTX) * keep));
        c.attention(q, got.data());
        double maxd = 0.0;
        const double err = rel_err(got, ref, &maxd);
        const double mib = static_cast<double>(c.live_count()) * 2.0 * KV_HEADS * HEAD_DIM / 1048576.0;
        const double bits = 16.0 * keep;
        std::printf("%-24s %4.0f%% %9.3f%% %11.4f %7zu %9.2f %8.1f\n", "importance (int8)", 100.0 * keep,
                    100.0 * err, maxd, c.live_count(), mib, bits);
        (void)ref_rms;
    }
}

} // namespace

int main(int argc, char** argv) {
    const char* path = argc > 1 ? argv[1] : "/tmp/models/Ternary-Bonsai-2-2B-PTQ1_0.gguf";
    const int warmup = argc > 2 ? std::atoi(argv[2]) : 8;

    NpuDevice dev;
    if (!dev.open(path, false)) {
        std::fprintf(stderr, "cannot open %s\n", path);
        return 1;
    }
    const DeviceTensor* wq = dev.tensor("blk.3.attn_q.weight");
    const DeviceTensor* wk = dev.tensor("blk.3.attn_k.weight");
    const DeviceTensor* wv = dev.tensor("blk.3.attn_v.weight");
    if (!wq || !wk || !wv) {
        std::fprintf(stderr, "no attention projections in block 3\n");
        return 1;
    }
    const std::size_t cols = wq->cols;
    const std::size_t nb = cols / QK_PTQ1_0;
    if (wk->rows != KV_HEADS * HEAD_DIM || wv->rows != KV_HEADS * HEAD_DIM) {
        std::fprintf(stderr, "unexpected k/v shape: %zu x %zu\n", wk->rows, wk->cols);
        return 1;
    }
    const Projector pq{wq->codes, wq->scales, 0, wq->rows, cols, nb};          // 8 heads of [q|gate]
    const Projector pk{wk->codes, wk->scales, 0, KV_HEADS * HEAD_DIM, cols, nb};
    const Projector pv{wv->codes, wv->scales, 0, KV_HEADS * HEAD_DIM, cols, nb};

    std::printf("== KV cache: what a long context actually costs here ==\n");
    std::printf("attention geometry: %zu query heads, %zu KV heads (GQA %zu:1), head_dim %zu\n",
                Q_HEADS, KV_HEADS, Q_HEADS / KV_HEADS, HEAD_DIM);
    std::printf("hidden %zu, %.0f attention layers of 24, cache = %zu values/token/layer\n", cols,
                ATTN_LAYERS, 2 * KV_HEADS * HEAD_DIM);
    const double per_tok = 2.0 * KV_HEADS * HEAD_DIM * 2.0 * ATTN_LAYERS;
    for (std::size_t ctx : {std::size_t(4096), std::size_t(32768), std::size_t(262144)})
        std::printf("  fp16: %7zu tokens -> %8.1f MiB of cache   (weights are 476 MiB)\n", ctx,
                    per_tok * static_cast<double>(ctx) / 1048576.0);
    std::printf("  int8: %7zu tokens -> %8.1f MiB          int4: %7zu tokens -> %8.1f MiB\n",
                static_cast<std::size_t>(32768), per_tok * 0.5 * 32768 / 1048576.0,
                static_cast<std::size_t>(32768), per_tok * 0.25 * 32768 / 1048576.0);

    // one query, from the real Q projection
    KvRng rng;
    std::vector<float> h(cols), q_raw(wq->rows), q(Q_HEADS * HEAD_DIM);
    for (std::size_t i = 0; i < cols; ++i) h[i] = rng.gauss();
    pq.apply(h.data(), q_raw.data());
    for (std::size_t hh = 0; hh < Q_HEADS; ++hh)              // q rows, skipping each head's gate
        std::memcpy(q.data() + hh * HEAD_DIM, q_raw.data() + hh * Q_STRIDE, sizeof(float) * HEAD_DIM);

    // ---- regime A: i.i.d. hidden states (attention is diffuse: nothing stands out)
    std::vector<float> K(CTX * KV_HEADS * HEAD_DIM), V(CTX * KV_HEADS * HEAD_DIM);
    std::vector<float> krow(KV_HEADS * HEAD_DIM), vrow(KV_HEADS * HEAD_DIM);
    for (std::size_t t = 0; t < CTX; ++t) {
        for (std::size_t i = 0; i < cols; ++i) {
            float v = rng.gauss();
            if ((rng.next() % 200u) == 0) v *= 8.0f;      // heavy tail, as real activations have
            h[i] = v;
        }
        pk.apply(h.data(), krow.data());
        pv.apply(h.data(), vrow.data());
        std::memcpy(&K[t * KV_HEADS * HEAD_DIM], krow.data(), sizeof(float) * KV_HEADS * HEAD_DIM);
        std::memcpy(&V[t * KV_HEADS * HEAD_DIM], vrow.data(), sizeof(float) * KV_HEADS * HEAD_DIM);
    }
    quality_report("i.i.d. hidden states (diffuse attention)", K, V, q.data(), warmup);

    // ---- regime B: correlated states with a recurring salient token (peaked attention, as text)
    {
        std::vector<float> prev(cols, 0.0f), salient(cols), hb(cols);
        for (std::size_t i = 0; i < cols; ++i) salient[i] = 2.5f * rng.gauss();
        for (std::size_t t = 0; t < CTX; ++t) {
            if (t % 64 == 0) {
                hb = salient;                              // a delimiter/sink that recurs
            } else {
                for (std::size_t i = 0; i < cols; ++i)
                    hb[i] = 0.93f * prev[i] + 0.37f * rng.gauss();
            }
            prev = hb;
            pk.apply(hb.data(), krow.data());
            pv.apply(hb.data(), vrow.data());
            std::memcpy(&K[t * KV_HEADS * HEAD_DIM], krow.data(), sizeof(float) * KV_HEADS * HEAD_DIM);
            std::memcpy(&V[t * KV_HEADS * HEAD_DIM], vrow.data(), sizeof(float) * KV_HEADS * HEAD_DIM);
        }
    }
    quality_report("correlated states + recurring salient token (peaked attention, like text)", K, V,
                   q.data(), warmup);

    // ---- cost: bytes read and time per decode step, on the cache alone
    std::printf("\n---- COST: one decode step's attention ----\n");
    std::printf("%-9s %6s %11s %11s %9s %11s\n", "context", "dtype", "MiB read", "ms/step", "GB/s",
                "vs fp16");
    double base_ms = 0.0;
    for (std::size_t ctx : {std::size_t(4096), std::size_t(16384), std::size_t(65536)}) {
        base_ms = 0.0;
        for (KvDtype d : {KvDtype::F16, KvDtype::I8, KvDtype::I4}) {
            PagedKvCache c;
            if (!c.init(static_cast<std::uint32_t>(KV_HEADS), static_cast<std::uint32_t>(HEAD_DIM), d,
                        d, ctx, false, static_cast<std::uint32_t>(Q_HEADS)))
                return 1;
            for (std::size_t t = 0; t < ctx; ++t)
                c.append(&K[(t % CTX) * KV_HEADS * HEAD_DIM], &V[(t % CTX) * KV_HEADS * HEAD_DIM]);
            std::vector<float> out(Q_HEADS * HEAD_DIM);
            const Clock::time_point t0 = Clock::now();
            c.attention(q.data(), out.data());
            const double ms = ms_since(t0);
            if (d == KvDtype::F16) base_ms = ms;
            std::printf("%-9zu %6s %11.1f %11.2f %9.2f %10.2fx\n", ctx,
                        d == KvDtype::F16 ? "fp16" : d == KvDtype::I8 ? "int8" : "int4",
                        static_cast<double>(c.bytes_read()) / 1048576.0, ms,
                        static_cast<double>(c.bytes_read()) / (ms * 1e6), base_ms / ms);
        }
    }
    std::printf("\nbytes read is what attention() touched for that one query across all %zu query\n"
                "heads, each reading its own KV head's row. Per token per attention layer the cache\n"
                "is %zu values, so 262144 tokens over 6 layers is %.1f GiB at fp16.\n",
                Q_HEADS, std::size_t(2) * KV_HEADS * HEAD_DIM,
                2.0 * KV_HEADS * HEAD_DIM * 2.0 * ATTN_LAYERS * 262144.0 / 1073741824.0);
    return 0;
}
