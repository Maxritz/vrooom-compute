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
| `include/npu_ternary.hpp` | PTQ1_0 ternary path: GGML block decode, bit-plane pack, GEMV/GEMM, `Act128` wide-group path with runtime DP4A/AVX2 selection |
| `include/npu_gguf.hpp` | read-only GGUF v2/v3 reader over `MappedFile` |
| `include/npu_sampling.hpp` | `Rng`, top-k / top-p / min-p, `accept_greedy_prefix`, `speculative_speedup` |
| `include/npu_draft.hpp` | `NGramDrafter` — prompt-lookup drafting, no model, no extra weights |
| `include/npu_head.hpp` | screened output head: strided/contiguous preview, shortlist, exact fallback |
| `include/npu_batch.hpp` | `ContinuousBatcher`: admission, chunked prefill, retire, `SweepCost` pricing |
| `include/npu_sched.hpp` | `CoreScheduler`: static / atomic-ticket / SPSC-ring dispatch to per-core instances |
| `include/npu_tune.hpp` | `probe()` device profile, `tune_prefetch_blocks`, `print_profile` |
| `include/npu_device.hpp` | `NpuDevice`: open/close, matvec, matvec_multi, lm_head, sweep, sample, drafter |
| `src/npu_bench.cpp` | smoke test + Q8_0/Q4_0 GEMV benchmark |
| `src/npu_ternary_bench.cpp` | loads a real `.gguf`, packs the ternary weights, verifies, sweeps |
| `src/npu_spec_bench.cpp` | sweep cost for 1..8 tokens, acceptance projections, head, n-gram drafter |
| `src/npu_head_bench.cpp` | exact vs screened head: bytes, ms, and top-1 agreement over N activations |
| `src/npu_batch_bench.cpp` | measures the sweep, fits `SweepCost`, prices 1/2/4/8-stream batching |
| `src/npu_isa_bench.cpp` | the ISA question: per-32 vs per-128 activation groups, `vpmaddubsw` vs `vpdpbusd` |
| `src/npu_prefill_bench.cpp` | prefill (M = 1..512 tokens) and decode on the device, separately |
| `src/npu_topology_bench.cpp` | grouped pool vs one instance per core, lockstep vs staggered pairs |
| `src/npu_sched_bench.cpp` | scheduler dispatch: static split vs atomic tickets vs SPSC ring |
| `src/npu_kv_bench.cpp` | KV cache: size arithmetic, quantisation quality, eviction, bytes read per decode step |
| `src/npu_attn_bench.cpp` | attention as a device op: correctness vs an f32 path, cost split by projection/cache read |
| `src/npu_quant_bench.cpp` | activation quantisation error per scheme, plus the cost of 4-bit/rot4 |

`NpuDevice::sweep_slice(slice, n_slices, act_for, out_for)` is the one-instance-per-core path: static
row partition, no per-tensor barriers, only a per-layer slice exchange. Measured **1.25x** lower
decode latency and 22.5 GB/s of weight stream (92 % of this box's raw-read ceiling) versus 18.8 GB/s
for the cooperating pool.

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

Measured on the 2-vCPU test box (Ternary-Bonsai-2 2B, 476 MiB image): one weight sweep is
**26.7 ms + 10.5 ms per extra sequence**, so batching eight streams gives 1.43×, a multi-token
sweep at 90 % draft acceptance projects 2.05×, and single-stream decode runs at 33 tok/s
(16 GB/s, above the box's measured 24.5 GB/s raw-read ceiling divided by two threads).

### ISA selection (what a Zen 3 machine actually gets)

`Act128` widens the activation group to the 128-weight ternary block, which lets the four packed
bit-planes share one int32 accumulate, one convert and one multiply. On top of that, `vpdpbusd`
(DP4A) is used **when the CPU has it** and `vpmaddubsw`+`vpmaddwd` otherwise — picked once at load,
one kernel body each, the way Veltra multiplexes `NB_MODE` 0/1/2:

| CPU | path | note |
|---|---|---|
| Zen 3 (AVX2, no VNNI) | `vpmaddubsw` fold | the only path that exists there |
| Zen 4 / Zen 5 (AVX-VNNI or AVX512-VNNI) | `vpdpbusd` | same speed here as the fold, see below |
| Ice Lake+ Xeon (AVX512-VNNI + VL) | `vpdpbusd` | |

Measured on an Ice Lake-SP Xeon: the wide group alone is **1.22× at 1 token and 1.90× at 8**
(38.0 → 31.2 ms and 202.5 → 106.6 ms), and switching those same kernels from
`vpmaddubsw` to `vpdpbusd` changes the time by **±1 %**. DP4A is real but it is not the lever:
past the wide group the limit is the load/convert stream, not the integer pipe. `npu_isa_bench`
prints both columns side by side on whatever machine it is run on.

### Prefill vs decode (Zen 3 ISA level, 2 threads, Ternary-Bonsai-2 2B)

Both sides AVX2-only: the NPU with `NPU_ISA_AVX2=1` (forces `vpmaddubsw`, the only path Zen 3 has),
llama.cpp built `-mavx2 -mfma -mf16c`. CPU numbers are whole-model; NPU numbers are the device's
weight stream and exclude attention/norm/SSM/sampling.

| workload | CPU engine | Virtual NPU | ratio |
|---|---:|---:|---:|
| decode | 21.8 – 23.2 t/s | 25.8 – 34.2 t/s | **1.4 – 1.5×** |
| prefill pp128 | 72.2 t/s | 70.2 – 76.6 t/s | ~1.05× |
| prefill pp512 | 64.6 t/s | 72.4 – 78.9 t/s | ~1.16× |

Decode is bandwidth-bound and the device wins it; prefill is compute-bound, the device is at
parity, and the CPU engine's AVX-512 build reaches 2.2× its own AVX2 prefill on this host — which
is exactly the lever Zen 3 does not have. See `TERNARY_REPORT.md` §6.

### Scheduler and quantisation, measured

| dispatch (2 instances, 476 MiB sweep) | ms | tok/s | GB/s |
|---|---:|---:|---:|
| cooperating pool | 30.5 – 31.1 | 32.2 – 32.7 | 15.3 – 15.6 |
| static split of the item list | 31.1 – 32.4 | 30.8 – 32.2 | 14.7 – 15.3 |
| **atomic ticket per item** | **18.7 – 24.9** | **40.2 – 53.5** | **19.2 – 25.5** |
| SPSC ring, 1x slices | 20.5 – 23.6 | 42.4 – 48.9 | 20.2 – 23.3 |

Activation quantisation error vs exact f32, same ternary weights: int8 per 32 → 0.87 %,
**int8 per 128 (shipping) → 1.67 %**, int16 per 128 → **0.006 %** at zero bandwidth cost.
rot4 (rotation + 4-bit) cannot compose with ternary weights — a rotated ternary matrix is dense —
so it is a 4-bit weight format: 2x the bytes, ~16 tok/s instead of 32.8. See `TERNARY_REPORT.md` §8.

**Weight formats.** Weights are read in the block format they are stored in, NVFP4-style: integer dot
per block, integer accumulate, one float flush per block against the block's own scale. `ptq1_0`,
`q8_0` and `q4_k` are implemented in `include/npu_formats.hpp` and dispatched through `gemv_any`, so
the loader does not reject a file for its block layout. Kernel output is checked against a scalar
`double` decode of the same bytes (<=2.6e-7 relative) by `npu_formats_bench`, which also reports the
per-format streaming rate -- see `TERNARY_REPORT.md` §11.
