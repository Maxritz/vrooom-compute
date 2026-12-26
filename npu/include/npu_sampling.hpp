#pragma once
// Sampling / decoding policy for the Virtual NPU.
//
// Kept on the device side on purpose: with a speculative decoder the accept step is as hot as
// sampling itself, and it must be bit-identical to what llama.cpp would have sampled, so both
// live next to the logits rather than in a frontend.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace npu {

// xorshift64* -- deterministic, no allocation, good enough for sampling and reproducible runs.
class Rng {
public:
    explicit Rng(std::uint64_t seed = 0x9E3779B97F4A7C15ull) : s_(seed ? seed : 1) {}
    std::uint64_t next_u64() noexcept {
        s_ ^= s_ >> 12; s_ ^= s_ << 25; s_ ^= s_ >> 27;
        return s_ * 0x2545F4914F6CDD1Dull;
    }
    float next_f32() noexcept {                       // [0, 1)
        return static_cast<float>(next_u64() >> 40) * (1.0f / 16777216.0f);
    }
    std::uint32_t below(std::uint32_t n) noexcept {   // unbiased enough for n < 2^31
        return n ? static_cast<std::uint32_t>(next_u64() % n) : 0u;
    }
private:
    std::uint64_t s_;
};

struct SampleParams {
    float temperature = 0.0f;   // 0 = greedy (argmax)
    int   top_k       = 0;      // 0 = off
    float top_p       = 1.0f;   // 1 = off
    float min_p       = 0.0f;   // 0 = off
};

inline std::size_t argmax(const float* x, std::size_t n) noexcept {
    std::size_t best = 0;
    float bv = x[0];
    for (std::size_t i = 1; i < n; ++i) if (x[i] > bv) { bv = x[i]; best = i; }
    return best;
}

// Greedy is the only mode that needs no scratch and no allocation; it is also the mode every
// correctness check in this tree uses.
inline std::size_t sample_greedy(const float* logits, std::size_t n) noexcept { return argmax(logits, n); }

// top-k / top-p / min-p / temperature over a candidate list. `scratch` holds n entries and must
// outlive nothing -- it is reused by the next call.
inline std::size_t sample_top(const float* logits, std::size_t n, const SampleParams& p,
                              Rng& rng, float* scratch) noexcept {
    if (p.temperature <= 0.0f && p.top_k <= 0) return sample_greedy(logits, n);

    float amax = logits[argmax(logits, n)];
    const float inv_t = p.temperature > 0.0f ? 1.0f / p.temperature : 1.0f;
    double sum = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const float e = std::exp((logits[i] - amax) * inv_t);
        scratch[i] = e;
        sum += static_cast<double>(e);
    }
    if (!(sum > 0.0)) return sample_greedy(logits, n);
    const float inv_sum = static_cast<float>(1.0 / sum);

    // Candidate order: index by descending probability without a full sort when top_k is small.
    std::vector<std::uint32_t> idx;
    const std::size_t want = p.top_k > 0 ? std::min<std::size_t>(static_cast<std::size_t>(p.top_k), n) : n;
    idx.resize(n);
    for (std::size_t i = 0; i < n; ++i) idx[i] = static_cast<std::uint32_t>(i);
    if (want < n) {
        std::partial_sort(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(want), idx.end(),
                          [&](std::uint32_t a, std::uint32_t b) { return scratch[a] > scratch[b]; });
        idx.resize(want);
    } else {
        std::sort(idx.begin(), idx.end(),
                  [&](std::uint32_t a, std::uint32_t b) { return scratch[a] > scratch[b]; });
    }

    const float pmax = scratch[idx[0]] * inv_sum;
    double kept = 0.0;
    std::size_t keep = 0;
    for (; keep < idx.size(); ++keep) {
        const float pr = scratch[idx[keep]] * inv_sum;
        if (pr < p.min_p * pmax) break;                       // min-p cut
        kept += pr;
        if (kept >= p.top_p) { ++keep; break; }               // top-p cut
    }
    if (keep == 0) keep = 1;

    float r = rng.next_f32() * static_cast<float>(kept);
    for (std::size_t i = 0; i < keep; ++i) {
        r -= scratch[idx[i]] * inv_sum;
        if (r <= 0.0f) return idx[i];
    }
    return idx[keep - 1];
}

// ---------------------------------------------------------------------------------------------
// speculation: how many of a draft's tokens a target pass actually accepts
// ---------------------------------------------------------------------------------------------

// Greedy verification: the draft is accepted while it matches the target's argmax, one extra
// token comes free from the same pass. Returns the number of accepted draft tokens.
inline std::size_t accept_greedy_prefix(const std::vector<std::size_t>& draft,
                                        const float* logits, std::size_t n_tokens,
                                        std::size_t vocab, std::vector<std::size_t>& out) noexcept {
    std::size_t accepted = 0;
    out.clear();
    for (std::size_t t = 0; t < n_tokens; ++t) {
        const std::size_t pick = argmax(logits + t * vocab, vocab);
        out.push_back(pick);
        if (t < draft.size() && pick == draft[t]) ++accepted;
        else if (t < draft.size()) break;                     // first mismatch ends the draft
    }
    return accepted;
}

// Expected speedup of a speculative decoder: one weight sweep produces (1 + a*(k-1)) tokens when
// a draft of k-1 tokens is accepted with per-token probability a.
inline double speculative_speedup(double accept_rate, double draft_len) noexcept {
    if (draft_len <= 0.0) return 1.0;
    return 1.0 + accept_rate * (draft_len - 1.0) / draft_len;
}

} // namespace npu
