#pragma once
// Continuous batching -- the scheduler half of a decode engine.
//
// A decode step is one weight sweep, so the *only* free throughput left on a bandwidth-bound device
// is to put more sequences through the sweep the sweep was going to make anyway. That is what this
// class does: it owns admission, chunked prefill and retirement, and it charges the batch for the
// measured sweep cost so a caller can see the aggregate tok/s before building a full decoder.
//
// Shape taken from Veltra (1 -> 8 streams = 2.93x aggregate on the same silicon): sequences enter
// and leave every tick, a long prompt is prefilled in chunks so it never stalls the streams that
// are already decoding, and no tick is ever idle while something is pending.
//
// It is device-side scheduling, not a frontend: nothing here knows about HTTP, sampling or chat.

#include <cstddef>
#include <cstdint>
#include <deque>
#include <vector>

namespace npu {

// Cost of one whole-model weight sweep carrying `n` sequences. Both numbers are *measured* on the
// target device (npu_batch_bench fits them): base_ms is the bytes one sequence must stream, and
// per_seq_ms is what each extra sequence adds to that same stream.
struct SweepCost {
    double base_ms    = 0.0;
    double per_seq_ms = 0.0;

    double ms(std::size_t n) const noexcept {  // n sequences' worth of tokens through one sweep
        return n == 0 ? 0.0 : base_ms + per_seq_ms * static_cast<double>(n - 1);
    }
};

struct SeqSlot {
    std::uint64_t id            = 0;
    std::uint32_t prompt_tokens = 0;
    std::uint32_t prefill_done  = 0;
    std::uint32_t max_new       = 0;
    std::uint32_t generated     = 0;
    bool          finished      = false;

    bool prefill_complete() const noexcept { return prefill_done >= prompt_tokens; }
};

struct BatchStats {
    std::uint64_t ticks          = 0;
    std::uint64_t prefill_tokens = 0;
    std::uint64_t decode_tokens  = 0;
    double        ms             = 0.0;

    double tok_per_s() const noexcept { return ms > 0.0 ? decode_tokens * 1e3 / ms : 0.0; }
};

struct TickInfo {
    std::size_t seqs           = 0;
    std::size_t tokens         = 0;   // prefill + decode tokens carried by this sweep
    std::size_t prefill_tokens = 0;
    double      ms             = 0.0;
};

// Round-based scheduler. Each step() retires what finished, admits what fits, prefills by chunks,
// and returns the batch for this sweep together with what that sweep costs.
class ContinuousBatcher {
public:
    explicit ContinuousBatcher(std::size_t max_batch, std::size_t prefill_chunk = 64,
                               SweepCost cost = {})
        : max_batch_(max_batch ? max_batch : 1),
          prefill_chunk_(prefill_chunk ? prefill_chunk : 1),
          cost_(cost) {}

    const SweepCost& cost() const noexcept { return cost_; }
    void set_cost(const SweepCost& c) noexcept { cost_ = c; }
    std::size_t max_batch() const noexcept { return max_batch_; }

    std::uint64_t submit(std::uint32_t prompt_tokens, std::uint32_t max_new) {
        SeqSlot s;
        s.id            = next_id_++;
        s.prompt_tokens = prompt_tokens;
        s.max_new       = max_new;
        // A zero-length prompt still needs one token to sample from, so it is treated as done
        // prefilling and decodes immediately.
        pending_.push_back(s);
        return s.id;
    }

    std::size_t pending() const noexcept { return pending_.size(); }
    std::size_t active() const noexcept { return active_.size(); }
    bool running() const noexcept { return !active_.empty() || !pending_.empty(); }
    const BatchStats& stats() const noexcept { return stats_; }
    const TickInfo& last_tick() const noexcept { return tick_; }
    const std::vector<SeqSlot*>& batch() const noexcept { return batch_; }

    // The frontend reports what a slot produced. `eos` or the length cap retires it.
    void on_token(std::uint64_t id, bool eos = false) {
        SeqSlot* s = find(id);
        if (!s || s->finished) return;
        ++s->generated;
        ++stats_.decode_tokens;
        if (eos || s->generated >= s->max_new) s->finished = true;
    }

    // Drop a request that the client abandoned (or that failed).
    void cancel(std::uint64_t id) {
        SeqSlot* s = find(id);
        if (s) s->finished = true;
        for (auto it = pending_.begin(); it != pending_.end(); ++it) {
            if (it->id == id) { pending_.erase(it); return; }
        }
    }

    const TickInfo& step() {
        // retire
        for (auto it = active_.begin(); it != active_.end();) {
            if ((*it)->finished) it = active_.erase(it); else ++it;
        }
        // admit, then chunk the prefills
        tick_ = TickInfo{};
        while (active_.size() < max_batch_ && !pending_.empty()) {
            run_.push_back(pending_.front());
            pending_.pop_front();
            active_.push_back(&run_.back());
        }
        batch_.clear();
        for (SeqSlot* s : active_) {
            if (!s->prefill_complete()) {
                const std::uint32_t left  = s->prompt_tokens - s->prefill_done;
                const std::uint32_t chunk = static_cast<std::uint32_t>(
                    left < prefill_chunk_ ? left : prefill_chunk_);
                s->prefill_done += chunk;
                tick_.prefill_tokens += chunk;
                stats_.prefill_tokens += chunk;
            }
            batch_.push_back(s);
            tick_.tokens += s->prefill_complete() ? 1 : 0;  // only finished prefills decode
        }
        if (tick_.prefill_tokens > tick_.tokens) tick_.tokens = tick_.prefill_tokens;
        tick_.seqs = batch_.size();
        // Charge the sweep once: prefill chunks and decode tokens ride the same weight stream, so
        // the cost is a function of how many tokens that stream has to carry.
        tick_.ms = cost_.ms(tick_.tokens);
        stats_.ms += tick_.ms;
        ++stats_.ticks;
        return tick_;
    }

    // Compaction: drop the retired slots' storage once nothing points at it any more.
    void compact() {
        std::deque<SeqSlot> keep;
        for (SeqSlot* s : active_) keep.push_back(*s);
        run_.swap(keep);
        active_.clear();
        batch_.clear();
        for (SeqSlot& s : run_) active_.push_back(&s);
    }

private:
    SeqSlot* find(std::uint64_t id) noexcept {
        for (SeqSlot* s : active_) if (s->id == id) return s;
        for (SeqSlot& s : pending_) if (s.id == id) return &s;
        return nullptr;
    }

    std::size_t max_batch_;
    std::size_t prefill_chunk_;
    SweepCost   cost_;
    std::uint64_t next_id_ = 1;
    std::deque<SeqSlot>  run_;       // stable addresses: pointers into it are handed out
    std::deque<SeqSlot>  pending_;
    std::vector<SeqSlot*> active_;
    std::vector<SeqSlot*> batch_;
    BatchStats  stats_{};
    TickInfo    tick_{};
};

} // namespace npu
