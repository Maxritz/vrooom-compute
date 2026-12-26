#pragma once
// Drafters for the speculative path -- the cheapest way to beat one-weight-sweep-per-token.
//
// A weight sweep is the floor on decode latency, so the only way past it is to put several
// tokens through one sweep. Veltra reaches ~1.9x raw DRAM bandwidth with an L3-resident EAGLE-3
// drafter plus an n-gram fallback; the n-gram half needs no model at all, which is why it is a
// device-side primitive here and not a frontend feature.

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace npu {

// Prompt-lookup drafter: hash the last `order` tokens, remember what followed them last time in
// this sequence, propose up to `max_len` tokens. Repetitive work (code edits, long documents,
// structured output) is exactly where this pays, and it costs one hash lookup per step.
class NGramDrafter {
public:
    explicit NGramDrafter(std::size_t order = 3, std::size_t max_len = 5)
        : order_(order ? order : 1), max_len_(max_len) {}

    void reset() noexcept { table_.clear(); history_.clear(); }

    void append(std::uint32_t token) {
        if (history_.size() >= order_) {
            const std::uint64_t key = hash(history_.data() + history_.size() - order_);
            auto it = table_.find(key);
            if (it == table_.end()) table_.emplace(key, token);
            else                   it->second = token;      // keep the most recent continuation
        }
        history_.push_back(token);
    }

    void append_all(const std::uint32_t* tokens, std::size_t n) {
        for (std::size_t i = 0; i < n; ++i) append(tokens[i]);
    }

    // Propose a continuation. Walks forward using the table, feeding each proposal back in, so a
    // repeated block can be drafted several tokens deep.
    std::vector<std::uint32_t> propose() {
        std::vector<std::uint32_t> draft;
        if (history_.size() < order_) return draft;
        std::vector<std::uint32_t> window(history_.end() - static_cast<std::ptrdiff_t>(order_), history_.end());
        for (std::size_t i = 0; i < max_len_; ++i) {
            const std::uint64_t key = hash(window.data());
            auto it = table_.find(key);
            if (it == table_.end()) break;
            draft.push_back(it->second);
            window.erase(window.begin());
            window.push_back(it->second);
        }
        return draft;
    }

    std::size_t order()   const noexcept { return order_; }
    std::size_t max_len() const noexcept { return max_len_; }
    std::size_t entries() const noexcept { return table_.size(); }

private:
    static std::uint64_t hash(const std::uint32_t* t) noexcept {
        std::uint64_t h = 0xcbf29ce484222325ull;                 // FNV-1a over the token window
        for (std::size_t i = 0; i < 4; ++i) {
            h ^= static_cast<std::uint64_t>(t[i]) + 0x9e3779b97f4a7c15ull;
            h *= 0x100000001b3ull;
            h ^= h >> 32;
        }
        return h;
    }

    std::size_t order_;
    std::size_t max_len_;
    std::unordered_map<std::uint64_t, std::uint32_t> table_;
    std::vector<std::uint32_t> history_;
};

} // namespace npu
