#pragma once
// Wildcat / Cobalt bounded aligned arena allocator ("No OOM in VROOOM").
// Zero malloc/free on the hot path, O(1) generation-bit reset (ATI HyperZ fast clear).

#include "npu_platform.hpp"
#include <cstddef>
#include <cstdint>
#include <new>

namespace npu {

class BoundedArena {
public:
    explicit BoundedArena(std::size_t capacity_bytes, std::size_t alignment = CACHE_LINE) noexcept
        : capacity_(capacity_bytes), alignment_(alignment) {
        if (capacity_bytes > 0) {
            base_ = static_cast<std::uint8_t*>(aligned_alloc_bytes(capacity_bytes, alignment));
            if (!base_) capacity_ = 0;
        }
    }

    ~BoundedArena() {
        aligned_free_bytes(base_);
    }

    BoundedArena(const BoundedArena&) = delete;
    BoundedArena& operator=(const BoundedArena&) = delete;

    BoundedArena(BoundedArena&& o) noexcept
        : base_(o.base_), capacity_(o.capacity_), offset_(o.offset_),
          alignment_(o.alignment_), generation_(o.generation_) {
        o.base_ = nullptr;
        o.capacity_ = 0;
        o.offset_ = 0;
    }

    // Bump-allocate aligned bytes. Returns nullptr cleanly on overflow ("No OOM").
    void* alloc_bytes(std::size_t bytes, std::size_t align = SIMD_ALIGN) noexcept {
        if (!base_ || align == 0) return nullptr;
        const std::size_t mask = align - 1;
        const std::size_t aligned_off = (offset_ + mask) & ~mask;
        if (aligned_off > capacity_ || bytes > capacity_ - aligned_off) {
            return nullptr;
        }
        offset_ = aligned_off + bytes;
        return base_ + aligned_off;
    }

    template <typename T>
    T* alloc_array(std::size_t count, std::size_t align = SIMD_ALIGN) noexcept {
        if (count == 0) return nullptr;
        if (count > (static_cast<std::size_t>(-1) / sizeof(T))) return nullptr;
        void* p = alloc_bytes(count * sizeof(T), align < alignof(T) ? alignof(T) : align);
        return static_cast<T*>(p);
    }

    // O(1) HyperZ-style fast clear: bump generation instead of memset-ing RAM.
    void reset() noexcept {
        offset_ = 0;
        ++generation_;
    }

    std::size_t capacity() const noexcept { return capacity_; }
    std::size_t used() const noexcept { return offset_; }
    std::size_t remaining() const noexcept { return capacity_ - offset_; }
    std::uint64_t generation() const noexcept { return generation_; }
    bool valid() const noexcept { return base_ != nullptr; }

private:
    std::uint8_t* base_ = nullptr;
    std::size_t capacity_ = 0;
    std::size_t offset_ = 0;
    std::size_t alignment_ = CACHE_LINE;
    std::uint64_t generation_ = 1;
};

} // namespace npu
