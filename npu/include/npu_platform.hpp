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


// ---------------------------------------------------------------------------------------------
// CPU feature probe (multiversioning support)
//
// The device ships one kernel body per ISA and picks at load time, the way Veltra does with
// NB_MODE 0/1/2. Zen 3 answers `avx512_vnni = false` and gets the vpmaddubsw path; Zen 4/5 and
// Ice Lake+ answer true and get vpdpbusd, which is DP4A's x86 spelling.
//
// Own CPUID probe rather than __builtin_cpu_supports: on MinGW/MSVC-style toolchains the builtin
// needs a runtime init call that is easy to forget, and this costs 30 lines.
// ---------------------------------------------------------------------------------------------
struct CpuCaps {
    bool avx2        = false;
    bool fma         = false;
    bool f16c        = false;
    bool bmi2        = false;
    bool avx512f     = false;
    bool avx512bw    = false;
    bool avx512vl    = false;
    bool avx512_vnni = false;   // vpdpbusd / vpdpwssd: DP4A for int8, the only real MAC win on x86
    bool avx_vnni    = false;   // VEX-encoded vpdpbusd (Zen 4/5, Alder Lake+), no AVX-512 needed
    bool amx_int8    = false;   // tile-based MMA; absent from every consumer part, present on SPR
    const char* vendor = "unknown";
};

inline CpuCaps detect_cpu_caps() noexcept {
    CpuCaps c;
#if NPU_ARCH_X64 && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    c.avx2    = __builtin_cpu_supports("avx2");
    c.fma     = __builtin_cpu_supports("fma");
    c.f16c    = __builtin_cpu_supports("f16c");
    c.bmi2    = __builtin_cpu_supports("bmi2");
    c.avx512f = __builtin_cpu_supports("avx512f");
    c.avx512bw= __builtin_cpu_supports("avx512bw");
    c.avx512vl= __builtin_cpu_supports("avx512vl");
#if defined(__GNUC__) && (__GNUC__ >= 11)
    c.avx512_vnni = __builtin_cpu_supports("avx512vnni");
    c.avx_vnni    = __builtin_cpu_supports("avxvnni");
#endif
#if defined(__GNUC__) && (__GNUC__ >= 12) && defined(__AMX_INT8__)
    c.amx_int8 = false;  // only reported when compiled with AMX enabled; never assumed
#endif
    c.vendor = "x86-64";
#elif NPU_ARCH_X64 && defined(_MSC_VER)
    int r[4];
    __cpuid(r, 0);
    c.vendor = "x86-64";
    __cpuidex(r, 7, 0);
    c.avx2 = (r[1] & (1 << 5)) != 0;
    c.bmi2 = (r[1] & (1 << 8)) != 0;
    c.avx512f  = (r[1] & (1 << 16)) != 0;
    c.avx512bw = (r[1] & (1 << 30)) != 0;
    c.avx512vl = (r[1] & (1u << 31)) != 0;
    c.avx512_vnni = c.avx512f && (r[2] & (1 << 11)) != 0;
    (void)__cpuid;  // fma/f16c need leaf 1; left to the build flags on MSVC targets
#endif
    return c;
}

// Cached: one CPUID per process.
inline const CpuCaps& cpu_caps() noexcept {
    static const CpuCaps caps = detect_cpu_caps();
    return caps;
}

// Which MAC path this process will actually use, as a string for logs and benches.
inline const char* mac_path_name() noexcept {
    const CpuCaps& c = cpu_caps();
    if (c.avx512_vnni && c.avx512vl) return "vpdpbusd (AVX-512 VNNI + VL, 256-bit)";
    if (c.avx_vnni)                  return "vpdpbusd (AVX-VNNI, 256-bit)";
    return "vpmaddubsw + vpmaddwd (AVX2, 256-bit)";
}

} // namespace npu
