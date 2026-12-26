#pragma once
// 3Dlabs Glint lock-free 64B command ring + Rendition Verite microcode op packets.
// Modeled directly on VROOOM's BoundedRing and TokenChunk concepts.

#include "npu_platform.hpp"
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace npu {

enum class OpCode : std::uint16_t {
    Nop        = 0,
    Copy       = 1,
    GemvQ8_0   = 2,
    GemvQ4_0   = 3,
    GemmF32    = 4,
    RmsNorm    = 5,
    RoPE       = 6,
    SwiGLU     = 7,
    Softmax    = 8,
    GqaAttn    = 9,
    Barrier    = 10,
    Fence      = 11,
};

// Fixed 64-byte cache-line-aligned POD command packet.
struct alignas(CACHE_LINE) CommandPacket {
    OpCode op = OpCode::Nop;
    std::uint16_t flags = 0;
    std::uint32_t m = 0;
    std::uint32_t n = 0;
    std::uint32_t k = 0;
    const void* src0 = nullptr;
    const void* src1 = nullptr;
    void* dst = nullptr;
    float scalar0 = 0.0f;
    float scalar1 = 0.0f;
    std::uint64_t fence_val = 0;
    std::uint64_t reserved = 0;
};
static_assert(sizeof(CommandPacket) == 64, "CommandPacket must fit in one 64B cache line");

// Lock-free SPSC ring buffer with 128B padding between head and tail.
template <typename T, std::size_t CapacityPow2>
class SpscRing {
    static_assert((CapacityPow2 & (CapacityPow2 - 1)) == 0 && CapacityPow2 >= 2,
                  "CapacityPow2 must be a power of 2 >= 2");
public:
    bool try_push(const T& item) noexcept {
        const std::size_t head = head_.load(std::memory_order_relaxed);
        const std::size_t next = (head + 1) & kMask;
        if (next == tail_.load(std::memory_order_acquire)) return false;
        buf_[head] = item;
        head_.store(next, std::memory_order_release);
        return true;
    }

    bool try_pop(T& out) noexcept {
        const std::size_t tail = tail_.load(std::memory_order_relaxed);
        if (tail == head_.load(std::memory_order_acquire)) return false;
        out = buf_[tail];
        tail_.store((tail + 1) & kMask, std::memory_order_release);
        return true;
    }

    bool empty() const noexcept {
        return head_.load(std::memory_order_acquire) == tail_.load(std::memory_order_acquire);
    }

    static constexpr std::size_t capacity() noexcept { return CapacityPow2 - 1; }

private:
    static constexpr std::size_t kMask = CapacityPow2 - 1;

    alignas(RING_PAD) std::atomic<std::size_t> head_{0};
    alignas(RING_PAD) std::atomic<std::size_t> tail_{0};
    alignas(CACHE_LINE) T buf_[CapacityPow2]{};
};

using CommandRing = SpscRing<CommandPacket, 1024>;

} // namespace npu
