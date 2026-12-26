# Virtual NPU (`npu/`)

A pure C++20 compute device for Zen 3 (`AVX2 + FMA + F16C + BMI2`), Windows 11 and Linux,
decoupled from any frontend API. See `TERNARY_REPORT.md` for measured results against a CPU
engine on a real ternary LLM.

| file | what it is |
|---|---|
| `include/npu_platform.hpp` | Win32 / POSIX primitives: aligned alloc, mmap, thread pinning, prefetch |
| `include/npu_arena.hpp` | `BoundedArena` — "No OOM", returns `nullptr` on overflow, O(1) reset |
| `include/npu_ring.hpp` | 64 B `CommandPacket` + 128 B-padded lock-free `SpscRing` |
| `include/npu_pool.hpp` | `WorkerPool`: 64 KiB private LDS scratchpad per worker, optional pinning |
| `include/npu_kernels.hpp` | Q8_0 / Q4_0 GEMV, GEMM, RMSNorm, RoPE, SwiGLU, softmax, GQA attention |
| `include/npu_ternary.hpp` | PTQ1_0 ternary path: GGML block decode, bit-plane pack, GEMV/GEMM, batch dispatch |
| `include/npu_gguf.hpp` | read-only GGUF v2/v3 reader over `MappedFile` |
| `src/npu_bench.cpp` | smoke test + Q8_0/Q4_0 GEMV benchmark |
| `src/npu_ternary_bench.cpp` | loads a real `.gguf`, packs the ternary weights, verifies, sweeps |

Build (no cmake needed for the benchmarks):

```sh
g++ -std=c++20 -O3 -Wall -Wextra -mavx2 -mfma -mf16c -I npu/include \
    npu/src/npu_kernels_zen3.cpp npu/src/npu_ternary_zen3.cpp npu/src/npu_ternary_bench.cpp \
    -pthread -o npu_ternary_bench
./npu_ternary_bench /path/to/Ternary-Bonsai-2-2B-PTQ1_0.gguf
```

Or with CMake (`npu_core`, `npu_bench`, `npu_ternary_bench` targets; MSVC `/arch:AVX2`,
GCC/Clang `-mavx2 -mfma -mf16c`, optional `-DNPU_TUNE_ZEN3=ON` for `-march=znver3`).
