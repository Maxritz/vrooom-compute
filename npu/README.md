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
| `include/npu_sampling.hpp` | `Rng`, top-k / top-p / min-p, `accept_greedy_prefix`, `speculative_speedup` |
| `include/npu_draft.hpp` | `NGramDrafter` — prompt-lookup drafting, no model, no extra weights |
| `include/npu_head.hpp` | screened output head: strided/contiguous preview, shortlist, exact fallback |
| `include/npu_batch.hpp` | `ContinuousBatcher`: admission, chunked prefill, retire, `SweepCost` pricing |
| `include/npu_tune.hpp` | `probe()` device profile, `tune_prefetch_blocks`, `print_profile` |
| `include/npu_device.hpp` | `NpuDevice`: open/close, matvec, matvec_multi, lm_head, sweep, sample, drafter |
| `src/npu_bench.cpp` | smoke test + Q8_0/Q4_0 GEMV benchmark |
| `src/npu_ternary_bench.cpp` | loads a real `.gguf`, packs the ternary weights, verifies, sweeps |
| `src/npu_spec_bench.cpp` | sweep cost for 1..8 tokens, acceptance projections, head, n-gram drafter |
| `src/npu_head_bench.cpp` | exact vs screened head: bytes, ms, and top-1 agreement over N activations |
| `src/npu_batch_bench.cpp` | measures the sweep, fits `SweepCost`, prices 1/2/4/8-stream batching |

Build (no cmake needed for the benchmarks):

```sh
g++ -std=c++20 -O3 -Wall -Wextra -mavx2 -mfma -mf16c -I npu/include \
    npu/src/npu_kernels_zen3.cpp npu/src/npu_ternary_zen3.cpp npu/src/npu_ternary_bench.cpp \
    -pthread -o npu_ternary_bench
./npu_ternary_bench /path/to/Ternary-Bonsai-2-2B-PTQ1_0.gguf
```

The device-level benches link the same objects plus `src/npu_head_zen3.cpp` and `src/npu_tune.cpp`:

```sh
g++ -std=c++20 -O3 -Wall -Wextra -mavx2 -mfma -mf16c -I npu/include \
    npu/src/npu_kernels_zen3.cpp npu/src/npu_ternary_zen3.cpp npu/src/npu_head_zen3.cpp \
    npu/src/npu_tune.cpp npu/src/npu_batch_bench.cpp -pthread -o npu_batch_bench
./npu_batch_bench /path/to/Ternary-Bonsai-2-2B-PTQ1_0.gguf 8 128 64
```

Or with CMake (`npu_core`, `npu_bench`, `npu_ternary_bench`, `npu_spec_bench`, `npu_head_bench`,
`npu_batch_bench` targets; MSVC `/arch:AVX2`,
GCC/Clang `-mavx2 -mfma -mf16c`, optional `-DNPU_TUNE_ZEN3=ON` for `-march=znver3`).

## The device surface

Everything an engine needs is one call away; kernels stay private to the device.

```cpp
npu::NpuDevice dev;
dev.open("model.gguf");                       // probe hardware, pack the device image
dev.matvec("blk.0.ffn_up.weight", x, y);      // y[rows] = W x
dev.matvec_multi(name, xs, n_tokens, y);      // N activations through one pass
dev.lm_head("token_embd.weight", x, logits, {});          // exact head (screened is opt-in)
dev.sweep(act_for, out_for);                  // one decode step's matvecs as a single dispatch
std::size_t tok = dev.sample(logits, n, params, rng);
auto batcher = dev.make_batcher(8);           // continuous batching priced by SweepCost
```

Measured on this device (2-thread Zen 3 VM, Ternary-Bonsai-2 2B): one weight sweep is
**35.6 ms + 22.4 ms per extra sequence**, so batching eight streams gives 1.17× and a multi-token
sweep at 90 % draft acceptance gives 1.61×. Past one token per sweep the device is compute-bound,
not bandwidth-bound — see `TERNARY_REPORT.md` §5.
