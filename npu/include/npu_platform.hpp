#pragma once
// Windows 11 (MSVC / clang-cl / MinGW) + Linux platform primitives
// for the Zen 3 Virtual NPU (pure C++20).

#include <cstddef>
#include <cstdint>
#include <thread>

#ifdef _WIN32
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #include <windows.h>
  #include <malloc.h>
#else
  #include <cstdlib>
  #include <fcntl.h>
  #include <pthread.h>
  #include <sys/mman.h>
  #include <sys/stat.h>
  #include <unistd.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
  #include <immintrin.h>
  #define NPU_ARCH_X64 1
#else
  #define NPU_ARCH_X64 0
#endif

namespace npu {

// Cache-line & Zen 3 constants (Ryzen 9 5900XT: 16c/32t, 2x 32 MiB CCDs)
inline constexpr std::size_t CACHE_LINE       = 64;
inline constexpr std::size_t RING_PAD         = 128; // avoid spatial prefetcher false sharing
inline constexpr std::size_t WORKER_LDS_BYTES = 64 * 1024; // 64 KiB private scratchpad (Matrox WRAM / VROOOM LDS)
inline constexpr std::size_t SIMD_ALIGN       = 32; // YMM / AVX2 256-bit (Number Nine wide aligned datapath)

inline void* aligned_alloc_bytes(std::size_t bytes, std::size_t alignment = CACHE_LINE) noexcept {
    if (bytes == 0) return nullptr;
#ifdef _WIN32
    return _aligned_malloc(bytes, alignment);
#else
    void* ptr = nullptr;
    if (posix_memalign(&ptr, alignment, bytes) != 0) return nullptr;
    return ptr;
#endif
}

inline void aligned_free_bytes(void* ptr) noexcept {
    if (!ptr) return;
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

inline void prefetch_t0(const void* ptr) noexcept {
#if NPU_ARCH_X64
    _mm_prefetch(static_cast<const char*>(ptr), _MM_HINT_T0);
#else
    (void)ptr;
#endif
}

inline void prefetch_t1(const void* ptr) noexcept {
#if NPU_ARCH_X64
    _mm_prefetch(static_cast<const char*>(ptr), _MM_HINT_T1);
#else
    (void)ptr;
#endif
}

inline void cpu_pause() noexcept {
#if NPU_ARCH_X64
    _mm_pause();
#else
    std::this_thread::yield();
#endif
}

// Pin current thread to a logical CPU index (used for CCD-aware ParaScale pinning).
inline bool pin_current_thread_to_cpu(std::size_t cpu_index) noexcept {
#ifdef _WIN32
    if (cpu_index >= 64) return false;
    DWORD_PTR mask = (DWORD_PTR{1} << cpu_index);
    return SetThreadAffinityMask(GetCurrentThread(), mask) != 0;
#elif defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (cpu_index >= CPU_SETSIZE) return false;
    CPU_SET(cpu_index, &set);
    return pthread_setaffinity_np(pthread_self(), sizeof(set), &set) == 0;
#else
    (void)cpu_index;
    return false;
#endif
}

// Zero-copy read-only memory mapping (SGI Cobalt unified memory style for GGUF weights).
class MappedFile {
public:
    MappedFile() = default;
    ~MappedFile() { close(); }

    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    MappedFile(MappedFile&& o) noexcept { swap(o); }
    MappedFile& operator=(MappedFile&& o) noexcept {
        if (this != &o) { close(); swap(o); }
        return *this;
    }

    bool open_readonly(const char* path) noexcept {
        close();
#ifdef _WIN32
        file_ = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, nullptr,
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file_ == INVALID_HANDLE_VALUE) { file_ = nullptr; return false; }
        LARGE_INTEGER sz{};
        if (!GetFileSizeEx(file_, &sz)) { close(); return false; }
        size_ = static_cast<std::size_t>(sz.QuadPart);
        mapping_ = CreateFileMappingA(file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!mapping_) { close(); return false; }
        data_ = static_cast<const std::uint8_t*>(
            MapViewOfFile(mapping_, FILE_MAP_READ, 0, 0, 0));
        if (!data_) { close(); return false; }
        return true;
#else
        fd_ = ::open(path, O_RDONLY);
        if (fd_ < 0) return false;
        struct stat st{};
        if (::fstat(fd_, &st) != 0) { close(); return false; }
        size_ = static_cast<std::size_t>(st.st_size);
        void* p = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (p == MAP_FAILED) { close(); return false; }
        data_ = static_cast<const std::uint8_t*>(p);
        return true;
#endif
    }

    void close() noexcept {
#ifdef _WIN32
        if (data_) { UnmapViewOfFile(data_); data_ = nullptr; }
        if (mapping_) { CloseHandle(mapping_); mapping_ = nullptr; }
        if (file_) { CloseHandle(file_); file_ = nullptr; }
#else
        if (data_) { ::munmap(const_cast<std::uint8_t*>(data_), size_); data_ = nullptr; }
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
#endif
        size_ = 0;
    }

    const std::uint8_t* data() const noexcept { return data_; }
    std::size_t size() const noexcept { return size_; }
    bool valid() const noexcept { return data_ != nullptr; }

private:
    void swap(MappedFile& o) noexcept {
        std::swap(data_, o.data_);
        std::swap(size_, o.size_);
#ifdef _WIN32
        std::swap(file_, o.file_);
        std::swap(mapping_, o.mapping_);
#else
        std::swap(fd_, o.fd_);
#endif
    }

    const std::uint8_t* data_ = nullptr;
    std::size_t size_ = 0;
#ifdef _WIN32
    HANDLE file_ = nullptr;
    HANDLE mapping_ = nullptr;
#else
    int fd_ = -1;
#endif
};

} // namespace npu
