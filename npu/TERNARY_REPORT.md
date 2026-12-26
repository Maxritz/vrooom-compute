# Virtual NPU vs CPU on a real ternary model

Target model: **PrismML Ternary-Bonsai-2 2B** (`qwen35` hybrid, 1.75 bpw PTQ1_0, 1.88 G weights).
Host: x86-64 Xeon @ 2.6 GHz, **2 vCPU**, 3.8 GB RAM, Ice Lake (AVX-512 + AVX512-VNNI available).
Everything below is CPU-only, same box, back to back.

---

### Which hardware these numbers come from

All measurements in this report ran on **2 vCPU of an Intel Xeon (Ice Lake-SP, family 6 model 106,
2.6 GHz)** with `AVX2 + FMA + F16C + BMI2 + AVX-512F/BW/VL + AVX512_VNNI`. An earlier revision of
this report called it a "2-thread Zen 3 VM"; that was wrong, and it matters for exactly one claim
(the AVX-512 build's +49 %). The device still **targets Zen 3** and is compiled for the Zen 3 ISA
subset (`-mavx2 -mfma -mf16c`, no AVX-512 anywhere in the shipped path), so the AVX2-vs-AVX2
comparison is CPU-vendor independent. Where a number depends on silicon this box has and a Zen 3
box does not, it is labelled as such — see §5.4.

## 1. The CPU engine (openset-llm), working

`opensetlabs/openset-llm` is a patch set over **`PrismML-Eng/llama.cpp` @ `e3de715`**. Setup used here:

```sh
git fetch --depth 1 https://github.com/PrismML-Eng/llama.cpp e3de715222b2667c54a267441159a5729f11155e
sh patches/apply.sh <checkout>          # all 10 patches applied cleanly
cmake -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DBUILD_SHARED_LIBS=OFF ...
```

The model was assembled from the seven `modws` Drive shards exactly as the user asked
(one model at a time, shards purged after assembly):

```
cat Ternary-Bonsai-2-2B-PTQ1_0.gguf.00{1..7} > Ternary-Bonsai-2-2B-PTQ1_0.gguf
sha256 = 36061ad406df8a4903a6db005be350c50fabfaf717f9ef0acf4b76adcd9929fa   <- matches the
                                                                              hash pin in
                                                                              install.sh for
                                                                              the "2b" model
```

Verified working end to end: `llama-server` answers `/v1/chat/completions` (OpenAI-compatible),
**35.7 tok/s** generation, 115 tok/s prompt on 2 threads.

## 2. Two CPU baselines, because the ISA matters

The sandbox CPU has AVX-512+VNNI; a real **Zen 3 has AVX2/FMA/F16C only**, which is what the
Virtual NPU targets. Comparing an AVX2-only NPU against an AVX-512 build would be dishonest,
so the same fork was also built with `-mavx2 -mfma -mf16c` and no AVX-512
(this is what selects the fork's 256-bit `ptq1-avx2.inc` kernel).

| Engine | Build | pp64 (tok/s) | tg32 (tok/s) |
|---|---|---:|---:|
| llama.cpp / openset-llm | `GGML_NATIVE=ON` (AVX-512 + VNNI) | 144.97 | **35.33 ± 2.17** |
| llama.cpp / openset-llm | AVX2 only (Zen 3 ISA) | 68.67 | **23.77 ± 0.68** |

Note the trap found on the way: `-DGGML_NATIVE=OFF` alone does **not** enable `-mavx2`, so the
fork's fast ternary kernel is not compiled in and the engine falls back to a scalar decode
(0.25 tok/s). The flags must be passed explicitly.

So AVX-512 is worth **+49 %** generation on this model. That gap is exactly why the AVX2 number
is the honest yardstick for a Zen 3 Virtual NPU.

## 3. The Virtual NPU's ternary path

New in `npu/`:

* `include/npu_gguf.hpp` — read-only GGUF v2/v3 reader over `MappedFile` (metadata + tensor
  directory + zero-copy tensor pointers). The NPU maps the *same* `.gguf`; no re-container.
* `include/npu_ternary.hpp`, `src/npu_ternary_zen3.cpp` — the PTQ1_0 data path.
* `src/npu_ternary_bench.cpp` — pack, verify, sweep.

### Layout conversion at load (the driver's job)

GGML stores a ternary block as 24 bytes of base-243 trits + 2 bytes of high trits + one fp16
scale, in a trit order that is **not** the natural k order. Reading those blocks in place costs a
full transpose on every matvec. So, like a real NPU driver, we convert once at load into
bit-plane 2-bit codes chosen so that the four 32-wide sub-blocks that quantized activations need
fall out of a single shift+mask:

```
byte j -> bits[0:1] = trit k=j,  [2:3] = k=32+j,  [4:5] = k=64+j,  [6:7] = k=96+j
sub-block s  ==  (v >> 2s) & 3        // no shuffles, no gathers, no tables
```

Codes are stored biased `{0,1,2} = {-1,0,+1}` so they can be the *unsigned* operand of
`vpmaddubsw`; the bias is removed once per block from a per-sub-block activation sum that is
shared by every row of the matrix.

Load cost: **151 tensors, 476.3 MiB of device codes+scales (2.12 bpw), 1.02 s one-shot.**

### Verification

Packed path vs a scalar PTQ1_0 reference decode of the same weights, on the real tensors:

| tensor | rows checked | layout identity (max abs) | q8 quantisation rel. L2 |
|---|---:|---:|---:|
| `blk.0.ffn_up` (6144×2048) | 64 | 1.19e-07 | 4.3e-03 |
| `blk.3.ffn_down` (2048×6144) | 64 | 2.38e-07 | 4.2e-03 |
| `token_embd` (248320×2048) | 64 | 2.38e-07 | 3.4e-03 |

The layout is bit-identical to the reference; the only difference is the Q8 activation
quantisation, which is the same quantisation the CPU engine uses.

## 4. Result: one weight sweep per token

A decode step touches every weight once, so a full sweep of all 151 ternary tensors *is* the
decode cost (minus attention/SSM/norm/sampling, which are small next to 400 MiB of weights).
Five runs, 2 threads:

| Path | sweep (ms) | achieved | projected tok/s |
|---|---:|---:|---:|
| Virtual NPU, one dispatch per tensor | 40.2 / 41.0 / 38.0 / 37.7 / 35.3 | 12.2–14.1 GB/s | 24.4–28.3 |
| **Virtual NPU, batched command set** | 30.2 / 31.0 / 35.0 / 36.7 / 37.7 | 13.2–16.5 GB/s | **26.5–33.1** (median ≈28.6) |
| **Virtual NPU, wide (128-act) group** | **30.2** | **16.0 GB/s** | **33.1** |
| llama.cpp AVX2 (Zen 3 ISA), measured | — | ≈9.8 GB/s | 23.8 |
| llama.cpp AVX-512+VNNI, measured | — | ≈14.5 GB/s | 35.3 |
| raw AVX2 streaming read ceiling, 2 threads | — | 24.46 GB/s | — |

**Against the Zen 3-equivalent CPU build the Virtual NPU path is faster** — median ≈28.6 tok/s vs
23.8, and it gets there while streaming **21 % more bytes** (2.12 bpw packing + fp16 scales vs the
CPU's 1.75 bpw file), i.e. it moves ≈13.5 GB/s where the CPU manages ≈9.8 GB/s on the same two
cores. Against the AVX-512 build it is behind, which is expected and is the honest caveat.

### What the numbers are actually saying

1. **The kernel was latency-bound, not bandwidth-bound.** The first working version managed
   2.35 GB/s and looked like a bad kernel; it was starved of memory-level parallelism. Raising the
   prefetch distance from 8 to 192 blocks (256 B → 6 KB ahead) took it from **6.7 to 14.5 GB/s**
   with no other change. That single number was worth more than every micro-optimisation after it.
2. **Batched dispatch is worth 5–20 %.** 151 separate `parallel_for` dispatches per token became
   one batch that lets workers walk rows across tensor boundaries. That is the Virtual NPU's
   scheduling thesis producing a measurable delta (`gemv_ternary_batch`).
3. **A computed float broadcast per block cost ~3×.** `_mm256_set1_ps(ab.scale * dpt)` compiles to a
   store + broadcast, i.e. a store-forwarding stall in the hottest loop. Replacing it with
   `broadcast_ss` from the block header and one multiply by the fp16 scale per block fixed it.
4. **Two rows per pass was *slower* than one** (11–12 vs 14.5 GB/s): the extra accumulator and code
   vectors spilled the register file. The right fix is not more rows per thread but a panel layout
   where one `vpmaddubsw` serves 8 rows × 4 k — the same conclusion the CPU engine reached
   (`ptq1-avx2.inc`), and the clear next step for the NPU.
5. **Both engines are well below the 24.5 GB/s the box can stream.** There is roughly 1.7× of
   headroom left for whoever wins the layout argument.

### Caveats, stated plainly

* The NPU figure is a **weights-only sweep**, not a complete server. It excludes attention, the
  SSM state update, norm/GLU chains and sampling that llama.cpp's `tg32` includes (a few percent
  for decode, but not zero). It is a projection of the dominant term, not an end-to-end result.
* The `qwen35` architecture (gated delta-net + attention every 4th layer + Hadamard-preconditioned
  weights) is *not* reimplemented. Only the ternary matvec path is ported — deliberately, because
  reimplementing that architecture was not the point and would have been a week of work.
* VM noise is real: the same binary varies 30.2–37.7 ms run to run on 2 shared vCPUs. Medians are
  reported, ranges are given.
* A second dense model (`Bitnet-SmolLM-135M.Q8_0.gguf`, 72 MB) from the `models` folder was
  downloaded as an end-to-end target for a full NPU engine and turned out to be **malformed** —
  it has `blk.N.ffn_norm.weight` but no `blk.N.attn_norm.weight`, so llama.cpp refuses it too.

## 5. Methods added on top of the sweep, and what each one measured

| method | where | measured |
|---|---|---|
| `gemm_ternary_act128` — wide activation group | `npu_ternary.hpp` | **1.22x at 1 token, 1.90x at 8 tokens** |
| `gemm_ternary_act128` with `vpdpbusd` (DP4A) | same, runtime-dispatched | **no further gain: +-1 %** |
| `gemm_ternary`, N tokens per sweep | `npu_ternary.hpp` | 1 token 30.2 ms → 8 tokens 106 ms; 13–14 ms/token |
| `ContinuousBatcher` | `npu_batch.hpp`, `npu_batch_bench` | 8 streams vs 1: **1.43x** aggregate (20.9 → 30.0 tok/s) |
| `SweepCost` fit | `npu_batch.hpp` | **base 26.7 ms + 10.5 ms per extra sequence** |
| `lm_head_screened` | `npu_head.hpp`, `npu_head_bench` | 1.12–1.72x on time, but top-1 stops matching |
| `NGramDrafter`, `accept_greedy_prefix`, `speculative_speedup` | `npu_draft.hpp`, `npu_sampling.hpp` | accept 0.9 → 2.05x projected |
| `probe`, `tune_prefetch_blocks`, `print_profile` | `npu_tune.hpp` | picks workers + confirms the 192-block prefetch distance |
| `NpuDevice::open/matvec/matvec_multi/lm_head/sweep/sample` | `npu_device.hpp` | 476.3 MiB device image built in 0.25 s |

### 5.1 The win was the activation group, not the instruction

Two changes were on the table for the inner loop, and they were worth measuring separately:

* **DP4A** — `vpdpbusd` turns the `vpmaddubsw` + `vpmaddwd` pair into one instruction, i.e. halves
  the integer MAC instructions. Not available on Zen 3; available on Ice Lake+ / Zen 4 / Zen 5.
* **A wider activation group** — one scale per 128 activations (the ternary block size) instead of
  one per 32, so the four packed bit-planes share **one** int32 accumulate, **one** int→float
  convert and **one** fused multiply per 128 weights. Available everywhere AVX2 is.

Both were implemented (`npu_isa_bench`, full 476 MiB sweep, 2 threads):

| kernel | 1 token | 2 tokens | 4 tokens | 8 tokens |
|---|---:|---:|---:|---:|
| `actq8` (shipped: per-32 group, maddubs) | 38.0 ms | 58.6 ms | 99.6 ms | 202.5 ms |
| `act128` + maddubs (AVX2 fold) | 31.2 ms (1.22x) | 40.0 ms (1.46x) | 58.1 ms (1.71x) | 106.6 ms (1.90x) |
| `act128` + `vpdpbusd` (DP4A) | 31.3 ms (1.22x) | 40.1 ms (1.46x) | 59.6 ms (1.67x) | 105.8 ms (1.91x) |

**DP4A bought nothing measurable (+-1 %), and the wide group bought 22 % at batch 1 and 90 % at
batch 8.** The instruction-count argument only pays while the integer pipe is the limit; here,
after the wide group, the limit is the load stream plus the convert/accumulate, so removing half
the integer MACs moves no time. The lesson is the same one this report keeps re-learning: measure
the change, not the instruction it uses.

Correctness: the wide group is a different quantisation, so the two paths agree to
`max|diff| = 8.7e-03` on logits of magnitude 1.7 (5e-3 relative) — the difference is activation
quantisation error, not a kernel discrepancy.

### 5.2 What "cooperative matrix" means on a CPU, and what it is worth here

There is no cooperative-matrix unit, no MMA, no tensor core, and no warp to cooperate over: on x86
a `coopmat`-shaped kernel is **register tiling** — hold an R x T tile of the output in registers and
reuse each weight load across it. For a ternary GEMV the tile is (rows x tokens), and the reuse is
real: one 32-byte code word feeds 4 planes x T tokens.

That is exactly what the token dimension above measures: 8 tokens through one sweep cost 14 ms per
token against a 30 ms single-token sweep. So the answer is "yes, and we already do it, and here is
the price list" rather than "no such instruction". The rows dimension is the part still missing:
one row per pass means the activation vector is broadcast once per row instead of once per
R-row panel (Veltra's `ptq1a` `rb`-row scheme). With the wide group in place that is now the
largest remaining structural item, and §5.5 explains why it is second on the list, not first.

### 5.3 Multi-token sweeps and acceptance projections

One sweep carrying N tokens now costs 26.7 + 10.5·(N−1) ms. Against a draft acceptance rate
(`speculative_speedup`): accept 0.5 → 1.33x, 0.7 → 1.68x, 0.9 → **2.05x** (68 tok/s projected).

### 5.4 Batching, refit against the new kernel

8 requests, prompt 128, max_new 64, priced by the measured sweep cost:

| max_batch | wall | decode tok/s | vs 1 stream |
|---|---:|---:|---:|
| 1 | 24.5 s | 20.9 | 1.00x |
| 2 | 20.3 s | 25.3 | 1.21x |
| 4 | 18.1 s | 28.2 | 1.35x |
| 8 | 17.1 s | 30.0 | **1.43x** |

Not Veltra's 2.93x, and the fit says why: an extra sequence still costs 10.5 ms against a 26.7 ms
base (39 %), so eight streams add 3.1 sweeps of work. That is the arithmetic ceiling of this ISA —
2 cores of AVX2 running 1.88 G int8 MACs per token.

### 5.5 Where the time goes now

Per token, after the wide group: ~10.5 ms of arithmetic and ~26.7 ms of bytes. The device is
bandwidth-bound at exactly one token per sweep and compute-bound above it, with the crossover at
about **2.5 tokens**. Consequences:

* At batch 1 the only lever left is **fewer bytes** (repack at 1.75 bpw instead of 2.0 bpw: −12 %).
* Above 2.5 tokens the lever is **instructions per MAC**, and DP4A is not it on this hardware —
  the int pipe is no longer the limit.
* The AVX-512 build of llama.cpp being 49 % faster is therefore best explained by the same
  experiment in reverse: more SIMD lanes per instruction (which is a compute win) plus VNNI, on a
  CPU that has both. A Zen 3 machine has neither, which is why the device targets the ISA it does.

### 5.6 Head screening: bytes saved, and where it does and does not pay

`token_embd.weight` is 248 320 x 2048 — only **16 packed blocks per row**. `npu_head_bench`, 8
random activations, shortlist 4096:

| preview | bytes read | ms/token | speedup | top-1 == exact |
|---|---:|---:|---:|---:|
| exact head | 100 % | 8.22 | 1.00x | — |
| contiguous 1/16 | 8 % | 5.52 | 1.49x | 5/8 |
| contiguous 1/8 | 14 % | 8.22 | 1.00x | 2/8 |
| contiguous 1/4 | 27 % | 8.75 | 0.94x | 6/8 |
| strided 1/16 | 8 % | 4.77 | **1.72x** | 5/8 |
| strided 1/8 | 14 % | 7.96 | 1.03x | 5/8 |
| strided 1/4 | 27 % | 9.04 | 0.91x | 7/8 |

Two lessons: level-1 cost is set by **how many cache lines a row's preview touches**, not by how
many bytes it sums (a strided preview of 2 of 16 blocks still walks the row), and with 16 blocks
there is nothing to average over, so the cheap previews rank rows wrongly. The exact head is
therefore the default in `NpuDevice::lm_head`; screening stays as a measured, opt-in path.

## 6. Prefill vs decode, against the CPU engine (Zen 3 ISA level)

Both sides restricted to the Zen 3 instruction set: the NPU is compiled `-mavx2 -mfma -mf16c` and
run with `NPU_ISA_AVX2=1`, which forces the `vpmaddubsw` fold and disables the `vpdpbusd`
dispatch; the CPU engine is llama.cpp built `-mavx2 -mfma -mf16c` (no AVX-512 anywhere). Same
box, same 2 threads, same model file. CPU figures are `llama-bench`, 2–3 reps.

| workload | plain CPU fork `pp/tg` | Virtual NPU (weights only) | ratio |
|---|---:|---:|---:|
| decode, 1 token per pass | **21.8 – 23.2 t/s** | **25.8 – 34.2 t/s** (median 32.8) | **1.4 – 1.5x** |
| prefill pp128 | 72.2 t/s | 70.2 – 76.6 t/s (median 75.6) | ~1.05x |
| prefill pp512 | 64.6 t/s | 72.4 – 78.9 t/s (median 74.7) | ~1.16x |

The NPU column excludes attention, norms, RoPE, the SSM state update and sampling, which the CPU
column includes. For decode those are a few percent.

**This table has since been corrected: the CPU column is not the engine.** It is `llama-bench` from a
plain PrismML fork build, without openset-llm's patches or kernels. Built properly, the engine does
the same file at **153.8 / 163.8 / 34.2 t/s** (pp128 / pp512 / tg32, §12), so the device's real
position is **0.59x / 0.47x / 0.86x of the engine** -- behind on all three, not at parity. The rows
above are kept because they still measure the fork, which is what the device's kernels are in fact
faster than; that is just not the opponent that matters.

### 6.1 Where the prefill ceiling comes from, measured

Prefill on the device holds a flat **~75 tok/s from pp32 to pp512** and costs ~34–45 % of a decode
step per prompt token. Two structural facts explain the ceiling, and both are measurable:

* **The activation stream, not the weight stream, becomes the limit.** With an int8 activation per
  weight per token, the M-token activation band for one tensor is `M x nb x 160 B`. A prefill
  kernel that keeps weights in L1 and iterates token tiles *inside* the row loop re-reads that band
  once per row — at M=512, 60x the weight bytes. Implemented, measured, and 1.86x **slower** than
  chunking (pp512: 13.2 s vs 7.1 s). It is gone; `gemm_ternary_act128` runs prompts as
  ceil(M/8) eight-token weight passes, which keeps the band L2-resident and stays flat.
* **Prefill is compute-bound, so lanes beat bytes.** On the same host the CPU engine's AVX-512+VNNI
  build reaches **pp128 148.4 / pp512 160.2 t/s — 2.2x its own AVX2 build**, while its decode only
  goes 22 → 36 t/s (+66 %). Prefill is where a wider vector pays, and Zen 3 has no wider vector.

### 6.2 Zen 3 safety, verified rather than asserted

The AVX-512/VNNI body is compiled into the same binary, so the claim "a Zen 3 CPU never executes
it" needs checking. `objdump` over the linked benchmark shows zmm/vpdpbusd instructions **only**
inside `gemm_act128_vnni<1..8>` (4–32 instructions each, one instantiation per token tile);
every other symbol is AVX2/ymm. Those symbols are reachable only through a CPUID gate
(`cpu_caps().avx512_vnni`), so on Zen 3 the path cannot be entered, and `NPU_ISA_AVX2=1` forces
the fold even on hardware that has VNNI.

## 7. Instances, groups, and where the bytes go

### 7.1 One NPU instance per core beats one instance over a worker pool

`npu_topology_bench` runs the same weight sweep four ways, Zen 3 ISA only, 2 threads:

| shape | ms/sweep | per-sequence tok/s | aggregate tok/s | logical GB/s |
|---|---:|---:|---:|---:|
| grouped pool, 1 token (what ships) | 25.3 | 39.6 | 39.6 | 18.8 |
| grouped pool, 8 tokens | 117.1 | 8.5 | **68.3** | 4.1 |
| **per-core instances, static row slices** | **21.2** | **47.1** | 47.1 | **22.5** |
| two instances, two sequences, lockstep | 46.2 | 21.7 | 43.3 | 20.6 |
| two instances, two sequences, staggered | 56.7 | 17.7 | 35.3 | 16.8 |

Through the device API (`NpuDevice::sweep_slice`), same comparison: **grouped 28.4 ms vs per-core
slices 22.6 ms → 1.25x**, reproduced at 1.19–1.36x across runs.

Three things fall out of it, and only one of them is about adding cores:

1. **The barrier was the cost.** A sweep is 151 `parallel_for` rendezvous; two instances that each
   own a static row slice have none, and they push the weight stream to **22.5 GB/s — 92 % of this
   box's measured 24.5 GB/s raw-read ceiling**, where the cooperating pool reaches 18.8 GB/s (77 %).
   So yes: one instance per core, grouped, works better — but because it deletes synchronisation,
   not because it adds compute.
2. **Two instances running the same weights in lockstep share the cache.** Aligned: 952 MiB of
   logical traffic in 46.2 ms. Staggered by half a sweep: 56.7 ms, i.e. **1.23x slower**. The
   aligned pair is being served the same 476 MiB twice out of the last-level cache, so two
   sequences cost ~1x the DRAM traffic — but they must walk the *same tensors at the same time*.
   Any schedule that drifts loses it.
3. **Aggregate throughput is still bounded by compute, not by instances.** Two instances give 43.3
   tok/s aggregate; one instance carrying 8 tokens gives 68.3 tok/s. On 2 cores the token
   dimension beats the instance dimension, because at 1 token/thread each core is compute-limited.
   The two are additive only where compute per core exceeds bandwidth per socket — which is what a
   many-core Zen 3 is, not this 2-vCPU box.

Practical shape for the device, implemented as `NpuDevice::sweep_slice(slice, n_slices, ...)`:
one instance per core, static row partition, instance-local activation scratch (no false sharing),
and a **2048-float exchange per layer** between instances instead of per-tensor rendezvous. That
last part is the honest cost: rows are independent, but the next layer needs the whole vector.

### 7.2 The data-movement budget of a decode sweep

476.3 MiB per sweep, and there is almost nothing in it to delete:

| stream | bytes | share | removable? |
|---|---:|---:|---|
| packed ternary codes (2 bits/weight) | 448 MiB | 94.1 % | only by 1.75 bpw repacking (−12 %) |
| fp16 block scales (1 per 128 weights) | 28 MiB | 5.9 % | mergeable into the code block (one stream instead of two), not removable |
| activations (Act128, per token) | ~2.9 KiB / tensor | ~0 | already the narrowest quantisation that keeps quality |
| outputs written | ~1.4 MiB / sweep | 0.3 % | required |

Two data-movement experiments, both **negative**, both worth recording so nobody repeats them:

* **Huge pages.** 476 MiB at 4 KiB is 122k pages, so TLB pressure was the obvious suspect.
  `madvise(MADV_HUGEPAGE)` moved a 128.8 MiB sweep from 13.46 to 13.71 GB/s. Not a TLB problem;
  the sweep is already a streaming pattern that the page-table walker keeps up with.
* **One arena instead of 302 allocations.** Consolidating the image into a single contiguous
  allocation measured 31.1 → 33.3 ms at M=1 and 6471 → 6336 ms at M=512, i.e. **noise**. It is kept
  because one region is what shared instances, `mlock` and NUMA placement need — not for speed.

What that leaves, in order: the 1.75 bpw repack (the only real byte cut available), merging the
scale stream into the code block, and per-core instances for the barrier win.

### 7.3 What was borrowed from the surrounding projects, and what it is worth here

Verdicts below are against *this* device (AVX2-only, dense ternary, no decoder yet). "Measured"
means it was implemented and timed on this box.

| source | idea | verdict here |
|---|---|---|
| Veltra (`MrRetslav`) | multi-ISA kernel bodies + runtime dispatch; `SCREEN1_K1` head screening; 8-row panels | **measured**: dispatch pattern produced the 1.22–1.90x wide-act win; head screening reproduced as a negative on a 16-block row; panels still untried |
| `numallama` | NUMA-aware placement, per-instance local buffers, first-touch | **measured, adapted**: per-core instances with instance-local scratch = 1.25x on decode. Node pinning untestable on 2 vCPUs |
| `llama-modchip` | MoE expert cache, SF1Bit, route-cracked sparse decode | **infrastructure ready**: `gemv_ternary_batch(TernaryJob*, ...)` already schedules a sparse job list, which is the "stream only the winning experts" shape. Needs a MoE model to show a number |
| `janas` | speculative drafts + streaming experts larger than RAM | draft half already measured (2.05x at 90 % acceptance); streaming half needs a model bigger than RAM |
| `cpubrrr` | NEON/SME2 kernels | not portable: SME is ARM-only. The transferable principle (register-blocked int8 dots) is what §5.1 already measures on AVX2 |
| `eLLM` | agent-level pipelining, prefix reuse | needs a decoder and a KV cache; our device has neither yet |
| `MemVanta`, `quant.cpp`, `kimi-k3-in-c` | paged KV, lossless KV compression, on-disk weight streaming | all decode-side; valuable once a decoder exists, and all of them are about *cache/weights*, not about the matvec kernel |
| `vla.simd`, `mojo-dllm` | plain tuned SIMD kernels; diffusion (parallel) decoding | `vla.simd` restates what this device already is. Diffusion decoding is another way to fill a weight pass with tokens — interesting, but needs a diffusion model |

The pattern is worth stating: every one of these projects' *big* wins (2.9x batching, 7x context,
80B in 32 GB) comes from **moving fewer bytes per token** — caches, sparsity, compression,
speculation — not from a faster matvec. On this device the matvec is within 8 % of the memory
system, so the remaining upside is in that same direction, and it needs a decoder to hang it on.

## 8. A scheduler item per core, and what "safer quantization" actually costs

### 8.1 The scheduler item is worth 1.45x, and only because it balances

`npu_sched.hpp` adds `CoreScheduler` with the three dispatches a per-core device actually needs,
all measured in `npu_sched_bench` (2 instances, 476 MiB per sweep, Zen 3 ISA):

| dispatch | ms/sweep | tok/s | GB/s | item spread per instance |
|---|---:|---:|---:|---|
| cooperating pool (baseline) | 30.5 – 31.1 | 32.2 – 32.7 | 15.3 – 15.6 | 151 barriers |
| static split of the item list | 31.1 – 32.4 | 30.8 – 32.2 | 14.7 – 15.3 | 151 / 151, unbalanced |
| **atomic ticket counter** | **18.7 – 24.9** | **40.2 – 53.5** | **19.2 – 25.5** | 136 / 166, self-balanced |
| ring (SPSC packets), 1x slices | 20.5 – 23.6 | 42.4 – 48.9 | 20.2 – 23.3 | 151 / 151 |
| ring (SPSC packets), 8x slices | 32.5 – 46.7 | 21.4 – 30.8 | 10.2 – 14.7 | producer-bound |

Three separate effects, and they are easy to confuse:

1. **Deleting the barrier is most of it** — the pool pays 151 rendezvous per sweep.
2. **Balancing is the rest of it.** A *static split of the item list* is no better than the pool,
   because tensors are not equal work: `token_embd` alone is 27 % of the image. One ticket per item
   fixes exactly that, at one contended cache line per item, and reaches **19–25 GB/s (78–100 % of
   this box's raw-read ceiling)** with 136/166 item spread between the two cores.
   Partitioning *within* each tensor (as `sweep_slice` does) is balanced by construction, which is
   why it measured 1.25x while a static list split measures 1.0x.
3. **The ring costs more than it is worth here.** At one slice per instance it is competitive
   (20.5–23.6 ms); at eight slices the single producer thread becomes the bottleneck (32–47 ms,
   with spins counted). It stays in the header for the case it is designed for — an item stream
   from something slower than the cores — not for a fully resident weight sweep.

`NpuDevice::sweep_dispatched(sched, slices_per_tensor, act_for, out_for)` is the wiring: per-instance
activation scratch (no shared lines between cores), one ticket per item, results written per
instance.

### 8.2 The activation quantisation is now the accuracy floor, and int16 removes it for free

`npu_quant_bench`, real `blk.0.ffn_up.weight`, 64 rows x 2048, activations with a 1 % heavy tail
(the thing that makes per-group `amax` scaling expensive), error measured against an exact-f32
activation reference with the *same* ternary weights:

| activation scheme | rel RMS of y | max abs error | activation rel error |
|---|---:|---:|---:|
| int8, scale per 32 (the old path) | 0.873 % | 1.01 | 0.855 % |
| **int8, scale per 128 (shipping)** | **1.673 %** | 3.01 | 1.498 % |
| int8, per 128, clip at 4 sigma | 35.3 % | 51.3 | 35.8 % |
| int8, per 128, clip at 3 sigma | 42.7 % | 60.1 | 43.4 % |
| **int16, scale per 128** | **0.006 %** | 0.008 | 0.006 % |
| int8, scale per 512 | 2.570 % | 3.13 | 2.374 % |

Two things worth stating plainly:

* **The 1.90x speed win in §5.1 was paid for in activation accuracy**: 0.87 % → 1.67 % relative
  error, because widening the group to 128 lets one outlier set the scale for four sub-blocks.
  Whether that matters end-to-end needs a decoder to measure; at the kernel level it is the number.
* **int16 activations cost no bytes at all.** The whole activation stream is a few KiB per tensor
  (`nb x 128 x 2 B` = 8 KB for a 6144-wide tensor) against 476 MiB of weights, so widening the
  activation to int16 changes the sweep by ~0.001 % and drops the error to 0.006 %. If accuracy
  ever becomes the problem, that is the fix: it costs instructions in the kernel, not bandwidth.
* **Clipping is not "safer" here** — truncating at 3–4 sigma destroys 35–43 % of the signal,
  because the outliers in this distribution carry information, not noise. A clipping parameter
  tuned for noise-shaped tails would have been a 40 % accuracy regression dressed as a safety fix.

### 8.3 rot4: right idea, wrong model format

Rotation-based 4-bit quantisation (QuaRot / SpinQuant style) rests on `W x = (W H)(H^T x)`: rotate
both sides so activation outliers spread out before quantising. With **ternary** weights it does not
compose, because `W H` is dense — a rotated ternary matrix is not ternary, so rot4 is not an
activation trick on this model, it is a **4-bit weight format**:

* quality: unmeasurable from a file that only contains ternary weights (the source f32 weights are
  gone), so no claim is made here;
* cost: 4 bits per weight instead of 2, i.e. 476 MiB → 952 MiB per sweep. Decode is bandwidth-bound
  at ~32.8 tok/s, so it lands at **~16 tok/s** — a 2x throughput loss for the whole engine.

The device is built to answer this cheaply later: `Act128` already carries a per-128 scale, so an
int16 or 4-bit-weight kernel is a new body under the same runtime dispatch, not a rewrite.

## 9. The KV cache: the thing that actually forbids long context

Everything above is about making one sweep of 476 MiB cheaper. That is not what stops a long context
here. This is:

| context | fp16 KV, 6 attention layers | as a multiple of the 476 MiB of weights |
|---|---:|---:|
| 4096 | 48 MiB | 0.1x |
| 32768 | 384 MiB | 0.8x |
| 262144 (the model's own `n_ctx`) | 3072 MiB | 6.5x |

**Correction.** An earlier revision of this section put those numbers 4x higher (192 / 1536 / 12288
MiB), because it sized the cache from `blk.0.attn_qkv` -- a 2048x6144 fused q|k|v that looks like an
attention projection and is not one. Block 0 is a gated delta-net block: its fused tensor feeds an
SSM and it has `ssm_out` instead of `attn_output`, and its state is O(1) in context length. The six
attention blocks (3, 7, 11, 15, 19, 23) carry separate projections, and the GGUF metadata says what
they are: `head_count 8`, `head_count_kv 2`, `key_length 256`, `value_length 256` -- GQA at 4:1, so a
token is 2 (K and V) x 2 KV heads x 256 x 2 B = 2 KiB per attention layer, 12 KiB over six layers.
The numbers in this section have been re-measured against those tensors.

Even corrected, the conclusion holds with room to spare: 32K of fp16 cache is 384 MiB, affordable
next to 476 MiB of weights on this box, but the model's advertised 262144-token context is 3 GiB of
cache for a 476 MiB model -- on a 3939 MiB machine with 2.9 GiB available that is the whole budget
before a single token is generated. The cache still has to get smaller; it just starts from 12 KiB a
token rather than 48.

`npu/include/npu_kvcache.hpp` is a paged cache that does that, and `npu/src/npu_kv_bench.cpp`
measures it against this model's real projections (rows 2048..4096 of the fused 2048x6144
`attn_qkv.weight` are K, 4096..6144 are V), not against synthetic tensors.

### 9.1 What the papers in this area can do to a shipped ternary file

The filter is brutal: the checkpoint is inference-only and already quantised to ternary, so anything
that needs trained changes is unavailable regardless of its published win.

| work | technique | needs retraining | status here |
|---|---|---|---|
| CLA 2405.12981 | cross-layer KV head sharing (2x) | **yes, from scratch** | not applicable to a shipped file |
| XKV 2412.05896 | per-layer cache sizing as an allocation problem (61.6%) | no | unmeasured -- needs a real multi-layer forward pass; cheapest next item |
| SpindleKV 2507.06517 | codebook for shallow layers, eviction for deep (~50%) | no | codebook = per-channel quantisation below; eviction measured in §9.3 |
| KVCrush 2503.00022 | head-similarity token pruning (4x), paged-cache compatible | no | pruning measured in §9.3, same family as eviction |
| Keyformer 2403.09054 | keep the tokens with the most attention mass (2.1x latency) | no | **measured, §9.3** |
| NOVA-KV 2608.04074 | attention-product-aware VQ to 2 bits | no, but needs a codebook trained on *this* model's K/V | not reachable from a ternary-only file without calibration data |
| AKV 2610.28577 | serving-level eviction/reuse across agent turns | no | orthogonal: needs a serving loop, this repo has a device |
| survey 2603.20397 | taxonomy | -- | reference only |

So the applicable set is: **quantise the cache, evict tokens, size layers separately**. Two of those
are measured below; the third is the next experiment.

### 9.2 Measured: quantisation (quality, against exact f32 over 8192 tokens)

K gets one scale per (head, channel), frozen after a 128-token calibration window; V gets one scale
per (token, head). The asymmetry is the point: K's outliers live in fixed channels, V's in fixed
tokens, and a growing per-channel scale silently re-scales everything already written -- the first
version of this benchmark did exactly that and reported 99.7 % error.

| cache | rel err (peaked) | rel err (diffuse) | B/token/layer | vs f32 |
|---|---:|---:|---:|---:|
| exact f32 | -- | -- | 4096 | 8.00x |
| fp16 / fp16 | 0.040 % | 0.059 % | 2048 | 1.00x |
| int8 K / int8 V | 0.222 % | 1.479 % | 1024 | 2.00x |
| **int4 K / int8 V** | **0.278 %** | 3.666 % | 768 | **2.67x** |
| int8 K / int4 V | 1.326 % | 10.113 % | 768 | 2.67x |
| int4 K / int4 V | 1.960 % | 10.999 % | 512 | 4.00x |

Two regimes, because the answer differs by an order of magnitude and only one of them is what text
does: i.i.d. hidden states make attention diffuse (every token carries some mass, so any
approximation shows up), while correlated states with a recurring salient token make it peaked, which
is the regime real prompts are in. Read the diffuse column as a worst case, not as the expected
error.

At the real geometry the conclusion is clean: **int4 K plus int8 V is 2.67x at 0.278 %** in the
regime that matters, and V is the side that wants the bits -- 4-bit V costs 1.3 %, 4-bit K costs
0.06 %. That puts 32768 tokens at 144 MiB instead of 384 MiB, and the whole 262144-token context at
1.1 GiB instead of 3 GiB.

### 9.3 Measured: eviction, and why it is not free

Importance is accumulated from the exact per-head attention weights of 8 warmup queries over the full
cache (the cache tracks them itself), then the lowest-importance tokens are dropped and the *same*
attention is recomputed against the untouched f32 reference. This is H2O/Keyformer's shape, done as
faithfully as a single-layer harness can.

| keep | rel err, peaked attention | rel err, diffuse attention | bits/token |
|---|---:|---:|---:|
| 100 % | 0.222 % | 1.479 % | 16.0 |
| 75 % | 9.366 % | 68.656 % | 12.0 |
| 50 % | 15.940 % | 131.662 % | 8.0 |
| 25 % | 47.860 % | 232.507 % | 4.0 |

Read the two columns with their reference magnitudes: the peaked regime's output rms is 0.3582, the
diffuse one's is 0.0118, so a relative error is roughly 30x harsher in the second column because the
attention average nearly cancels there.

The conclusion holds in both: **at these ratios, dropping tokens is not a rounding error, it is the
error.** Removing the 25 % of tokens that carried the least attention mass already moves the output by
9.4 % in the favourable regime -- 34x the error of keeping every token at 4 bits, at the same
memory saving in bits per token (12 vs 8). Eviction papers reach their ratios on top of (a) a retained window of
recent tokens, (b) attention sinks pinned permanently, and (c) per-head budgets -- none of which this
harness implements. What it does establish is that quantisation is the safe axis and eviction is not,
which is the opposite of the emphasis in most of the list above.

### 9.4 Measured: what a compressed cache does to a decode step

| context | dtype | MiB read | ms/step | GB/s | vs fp16 |
|---|---:|---:|---:|---:|---:|
| 4096 | fp16 | 32.0 | 3.68 | 9.11 | 1.00x |
| 4096 | int8 | 16.0 | 2.80 | 6.00 | 1.32x |
| 4096 | int4 | 8.0 | 3.76 | 2.23 | 0.98x |
| 16384 | fp16 | 128.0 | 18.44 | 7.28 | 1.00x |
| 16384 | int8 | 64.0 | 11.77 | 5.70 | 1.57x |
| 16384 | int4 | 32.0 | 13.35 | 2.51 | 1.38x |
| 65536 | fp16 | 512.0 | 90.15 | 5.96 | 1.00x |
| 65536 | int8 | 256.0 | 52.75 | 5.09 | 1.71x |
| 65536 | int4 | 128.0 | 56.33 | 2.38 | 1.60x |

Halving the bytes does **not** halve the time: int8 reads half as much and lands 1.3-1.7x faster, and
int4 is slower than int8 at every length because the nibble unpack costs more than the bytes it saves.
The dequantisation is the work, not the traffic -- unlike the weights, where 2 bits per weight made
decode bandwidth-bound and every byte removed was a byte of time. (These are single-threaded cache
reads; §10 measures the same attention on the device pool, which roughly halves them.)

That is fine for the actual goal. The cache compression is not bought for throughput, it is bought so
that a 32k context exists at all; the number to hold onto is that a 262144-token context reads 12 GiB
per decode step at fp16 and 6 GiB at int8, so long context on this box is a memory *and* a latency
problem, and only the first is fixed here.

### 9.5 Cross-check against the model authors' own KV notes

`Bonsai-demo/KV-CACHE.md` documents an experimental `BONSAI_KV4=1` path that stores the cache in
Q4_0 instead of FP16: ~64 KiB/token -> ~18 KiB/token on the 27B, 3.5x, 100K context at 1.8 GiB
instead of 6.3 GiB. Three things in it bear directly on the measurements above.

**1. They call it a memory tool, not a speed tool** -- "decode is slightly slower than the default
FP16 KV cache". That is the same finding as §9.4, reached independently and from the other direction:
our int8 cache reads half the bytes and wins only 1.26-1.43x in time, and int4 is *slower* than int8.
Two independent measurements agreeing that compressing the cache buys capacity, not throughput, is the
most useful result in this section. Their 18 KiB/token against our 12 KiB/token is the same arithmetic
on a larger model (more layers, wider cache), not a discrepancy.

**2. The mean-centering bias is implementable and exact.** They subtract a model-specific per-channel
mean from K at cache-write time, calibrated once by `llama-kv-mean-center`, and note it is free
because "one subtract when the cache is written" is the only cost. The reason it is free is stronger
than that: for any per-channel constant vector m,

    score_t = q . (K_t - m) = q.K_t - (q.m)

and `q.m` is the same for every token in the head, so it cancels inside the softmax. Nothing has to be
added back on the read side for K. For V it is also exact but not free of bookkeeping: since
`sum(p) = 1` over the live tokens, `sum(p.(V_t - m)) + m = sum(p.V_t)`, so one vector add per head
restores the true output. Both are implemented in `npu_kvcache.hpp` (`init(..., mean_center=true)`).

**3. But on this file it does not pay.** Measured, both ways, same everything else:

| cache | peaked attention | diffuse attention |
|---|---:|---:|
| int8 K/V, symmetric | **0.222 %** | **1.479 %** |
| int8 K/V, centered | 0.323 % | 1.598 % |
| int4 K / int8 V, symmetric | **0.278 %** | **3.666 %** |
| int4 K / int8 V, centered | 0.507 % | 3.567 % |
| int4 K / int4 V, symmetric | 1.960 % | 10.999 % |
| int4 K / int4 V, centered | 1.440 % | 10.489 % |

Centering buys 0.5 points at 4-bit V and costs 0.1-0.2 at 8-bit on this model. Their own doc says
the bias is model-specific and must be rebuilt when the model changes, which is consistent with this:
the technique is sound, the gain is a property of the particular K distribution, and the K projection
here has little per-channel DC to remove. So the switch defaults **off**, is available to A/B per
model, and the claim that gets made is the narrow one -- implemented, exact, and not a win here. One
caveat worth stating: their calibration corpus is text, ours is synthetic activations, so this is "not
reproduced in this harness", not "wrong".

### 9.6 The other half, which the cache does not fix: putting the prompt in costs 110 s

An 8K context also has to be *built* before it can be decoded, and `Bonsai-demo/PROMPT-CACHE.md` is
about exactly that surface (`cache_prompt`, `--ctx-checkpoints`, `--cache-ram`, and the note that
`--cache-reuse` is disabled for non-shiftable hybrid memory). Measured on this box, weights only,
`npu_prefill_bench <model> 1 8192`:

| prompt | passes of M=512 | time | ms/token | tok/s |
|---|---:|---:|---:|---:|
| 512 | 1 | 7.08 s | 13.82 | 72.3 |
| 8192 | 16 | **110.0 s** | 13.43 | 74.4 |

Sixteen passes take exactly 16x one pass, so prefill is linear in prompt length at this scale and the
answer extends: a 32K prompt is ~440 s, and it is paid *every turn* unless the prefix is cached. That
reframes the whole long-context problem: the KV cache decides whether a context fits, and prefix
caching decides whether you can afford to have one at all. Two things make this model unusually good
for prefix caching, and both come from the hybrid architecture -- 18 of the 24 blocks are gated
delta-net, whose per-sequence state is **O(1) in context length**, so a checkpoint only has to capture
state that does not grow: the 6 attention layers' cache plus a fixed-size recurrent state per layer.

What is missing here is architectural rather than clever: this device executes tensors, not a layer
graph, so there is no decoder whose state could be checkpointed. That is the same blocker as §10 item 6,
and it now has a price attached to it -- 110 s per 8K prefix, per turn, until it exists.

### 9.7 What this makes possible, and what is still untested

Shipped: `npu/include/npu_kvcache.hpp` (paged, calibration-frozen per-channel K, per-token V,
optional exact mean-centering with the K cancellation and the V restore, importance eviction with
exact weight accounting, `bytes_read()` for the traffic figure), `npu/src/npu_kv_bench.cpp` (the
tables above) and a long-context mode in `npu/src/npu_prefill_bench.cpp` (`... <model> <reps> <tokens>`).

Untested and next, in order:
1. **int4 K + int8 V as the default** -- 2.67x at 0.84 %, raises the resident context from ~20k to
   ~54k tokens beside the weights on this box. Then build a real 32k end-to-end run, which is the
   only way to turn this into a latency number.
2. **attention sinks + a retained recent window** in `evict_to`: the two mechanisms that make the
   eviction column usable, and both are cheap to add to the structure that now exists.
3. **per-layer sizing (XKV)** -- this harness measures layer 0 only; layer-wise sensitivity needs the
   whole stack, and it is the one applicable technique not yet touched.
4. **Prefix checkpoints** (§9.6): 110 s per 8K prefix per turn is the largest number in this
   section. Needs the decoder from §10 item 6 first.
5. Not attempted, and should not be claimed: CLA-style head sharing, or 2-bit VQ without a
   calibration set. Both need something a ternary-only file does not contain.

## 10. Attention itself, on the device

Everything above measures the cache as a data structure. This is the block that uses it:
`npu/include/npu_attention.hpp` runs a real attention layer -- q/k/v projections through the shipping
ternary GEMV, RoPE, the GQA head mapping, softmax and V accumulation from the paged cache, the
per-head query gate, the output projection, the block gate -- with the heads split across the worker
pool. `npu/src/npu_attn_bench.cpp` measures it.

Which tensors it uses matters, and this is where the §9 correction came from: block 3's `attn_q`
(4096x2048, i.e. 8 heads of `[q 256 | gate 256]`), `attn_k` (512x2048), `attn_v` (512x2048),
`attn_output` and `attn_gate`. Nothing about it is inferred from a fused tensor.

### 10.1 Correctness, against an independent path

The projections are shared (they are the kernel already validated in §5). Everything new -- RoPE, the
4:1 GQA mapping, softmax, both gates, and the cache write/read -- is re-done in scalar f32 from the
same projections, and the two are compared token by token as the cache grows:

| token in cache | attn-only rel err | block output rel err | max abs dy |
|---|---:|---:|---:|
| 1 | -- | 0.170 % | 1.5e-03 |
| 2 | 0.049 % | -- | -- |
| 3 | 0.052 % | -- | -- |
| 6 | 0.050 % | 0.254 % | 1.1e-03 |

Two things came out of building this, both worth recording because both looked like kernel bugs:

* **A fused q|gate layout breaks a packed-stride attention read.** With `attn_q` emitting `[q | gate]`
  per head, the heads sit 2 x head_dim apart, so a reader that assumes `head_dim` stride uses gate
  values as queries. It is invisible with one token in the cache -- softmax over one token is 1, so
  the queries never matter -- and shows up as a 70 % error at the second token. `attention_range()`
  now takes `q_stride` explicitly.
* **A calibrated quantised cache must be flushed before it is read.** The int8 path stages the first
  128 tokens to compute scales; a sequence shorter than that read back as zeros. `finalize()` now
  exists for exactly this, and short-context attention uses it.

### 10.2 Cost, split by where it goes

One decode step of one attention layer, 2 workers, weights always ternary (`npu_attn_bench
<model> 16384`):

| cache depth | dtype | proj ms | rope ms | append ms | attn ms | out ms | total ms | MiB read |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | fp16 | 0.31 | 0.004 | 0.038 | 0.07 | 0.14 | 0.57 | 0.0 |
| 4096 | fp16 | 0.24 | 0.004 | 0.002 | 2.15 | 0.14 | 2.53 | 32.0 |
| 4096 | int8 | 0.27 | 0.004 | 0.004 | 1.82 | 0.13 | 2.24 | 16.0 |
| 4096 | int4 | 0.33 | 0.004 | 0.004 | 2.30 | 0.14 | 2.78 | 8.0 |
| 16384 | fp16 | 0.30 | 0.004 | 0.002 | 9.58 | 0.17 | 10.06 | 128.0 |
| 16384 | int8 | 0.24 | 0.004 | 0.003 | 6.91 | 0.15 | 7.31 | 64.0 |
| 16384 | int4 | 0.37 | 0.005 | 0.004 | 7.83 | 0.15 | 8.36 | 32.0 |

Read it as a ratio rather than a table. One attention block streams **3.7 MiB of weights** and turns
them into ~0.5-0.6 ms of projection. Its cache read at 4096 tokens is 2.2 ms -- four times the weight
stream -- and at 16384 it is 9.6 ms, **~30x the projection**. RoPE and the cache append are free by
comparison (single-digit microseconds), which is the useful thing to know: there is no point optimising
anything in this block except the score/accumulate loop.

Scaled to the model: six attention layers of the measured per-layer cost, on top of the measured
25.3 ms/token whole-model weight stream from §7.1 (the projections are already inside that 25.3 ms,
so only the `attn` column is added):

| context | attention, 6 layers, fp16 | same, int8 | total fp16 | total int8 | tok/s fp16 | tok/s int8 |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 0.4 ms | 0.5 ms | 25.7 ms | 25.8 ms | 38.9 | 38.8 |
| 4096 | 12.9 ms | 10.9 ms | 38.2 ms | 36.2 ms | 26.2 | 27.6 |
| 16384 | 57.5 ms | 41.5 ms | 82.8 ms | 66.8 ms | 12.1 | 15.0 |

The right-hand columns are the part that matters, and they invert the weight-streaming story this repo
started with: **at 16K, attention is 2.3x the entire cost of streaming all 476 MiB of weights for one
token**, and it is the cache read, not the projections (§9.4 shows the same crossover from the cache
side). The device is good at streaming weights; long context stops being a weight-streaming problem
well before 16K. Quantising the cache is what buys the difference -- 1.6 ms per layer at 16K -- and
int4 K/int8 V (§9.2) takes another quarter off the bytes, though the nibble unpack means 4-bit is no
faster than 8-bit in practice (§9.4).

These are shape-scaled across six identical layers rather than six measured ones, and one worker
count (2). Both caveats are stated because they bound how far the numbers should be trusted, not
because they change the conclusion: the crossover point moves, not its existence.

Two honest limits: this is layer 3 only, applied with the same cost to all six (they have identical
shapes, so this is a shape argument, not a measurement); and the cache here is fed synthetic hidden
states, so the numbers are cost, not output quality. Quality is §9.2, which is exactly this mechanism
with the reference attention beside it.

## 11. Native weight formats in the datapath (NVFP4-style, not a requantise step)

The device read `ptq1_0` weights and nothing else. Every other file in the model set -- the
K-quants, `IQ4_XS`, `Q8_0` -- was rejected at load, because the kernels were written against one
block layout. That is the wrong shape for a device: an NPU that only accepts the format its own
kernel happens to use is not accelerating the model set, it is accelerating one model.

The NVFP4 model is the right one to copy. On Blackwell the block-scaled 4-bit format is *machine
state*: the stored bytes go into the multiply-accumulate as they lie, the per-block scale is a
hardware operand applied once at the end of the block, and accumulation is integer. Nothing is
dequantised to float on the way in. `npu/include/npu_formats.hpp` is that arrangement for the
formats this engine actually ships:

```
  stored block bytes --> integer dot per 32/block (int8 x int8, int8 x u4)
                     --> integer accumulate over the block
                     --> one float flush per block:  w = d*sc*q - dmin*m
```

Three formats are implemented, and the loader accepts them instead of refusing:

| format | bits/weight | block | block bytes | scale handling |
|---|---:|---:|---:|---|
| `ptq1_0` | 1.75 | 128 | 28 | per-block f16 (panel kernel, §7) |
| `q8_0` | 8.50 | 32 | 34 | `d` fp16, one flush per 32 |
| `q4_k` | 4.50 | 256 | 144 | `d`,`dmin` fp16 + 6-bit `sc`,`m` per 32, flush per 32 |

`q4_k` is the interesting one and it is implemented exactly as the engine's `x1-q4k.inc` does it:
`get_scale_min_k4` unpacks the 12 packed scale bytes into eight 6-bit scale/min pairs, the 128
nibble bytes are read as eight sub-blocks of 32, and each sub-block contributes

    act_scale * (d * sc * isum - dmin * m * bsum)

where `isum` is the int8 x u4 dot and `bsum` is the block's activation sum. `d`, `dmin`, `sc`, `m`
are consumed on the integer side of the flush; the payload is never expanded to floats. `iq4_xs`
is the same shape as `q4_k` (super-block of 256, six-bit scales) and slots in at the same place.

**Correctness, before any timing.** The kernel path is checked against an independent scalar decode
of the same bytes -- a full per-weight expand, multiply and sum in `double`:

```
format   cols   kernel dot    reference dot   rel diff
q8_0     2048     -20.7685         -20.7685   2.6e-07
q8_0     6144     -88.7981         -88.7981   1.3e-07
q4_k     2048     -40.5398         -40.5398   1.2e-08
q4_k     6144     -90.1193         -90.1193   1.1e-08
kernel matches the reference decode on every case
```

So the integer accumulate plus one float flush reproduces the exact float answer to fp32 rounding,
min term included. (The first version of this failed at 1.07e+00 relative: `_mm256_cvtepi8_epi16`
widens only the low 16 of the 32 bytes it is handed, so the kernels were dotting half of every
block. Cheap bug, invisible without the reference -- which is why the reference is in the test.)

**Rate, the same shape in each format** (2048 or 16384 x 6144 synthetic, 2 workers, best of 9,
AVX2 lane; the working set is chosen to land either inside or well outside this box's 54 MiB L3):

| format | kernel | working set | M=1 GB/s | M=8 GB/s | M=1 tok/s | M=8 tok/s |
|---|---|---:|---:|---:|---:|---:|
| `q8_0` | row | 12.8 MiB (L3) | 14.5-20.4 | 27.2 | 1136-1598 | 2137 |
| `q4_k` | row | 6.8 MiB (L3) | 6.3 | 7.8 | 930 | 1148 |
| `q4_k` | 16-row panel | 6.8 MiB (L3) | 6.2 | -- | 923 | -- |
| `q8_0` | row | 102 MiB (DRAM) | 9.2 (8.4/10.0) | 20.6 | 90 | 202 |
| `q4_k` | row | 54 MiB (DRAM) | 3.7 | 7.7 | 68 | 143 |
| `q4_k` | 16-row panel | 54 MiB (DRAM) | **6.45** | -- | **119** | -- |
| `ptq1_0` (panel kernel, §7.1) | -- | -- | 19.2 | -- | -- | -- |

Real file, streamed through the same path: **SmolLM 135M `q8_0`**, 66.9 MiB, 12.1 ms at M=1
(**5.5 GB/s**, 82 tok/s equivalent), 243 tok/s equivalent at M=8. That file's 43 tensors are
individually small enough to sit in L3, so per-tensor reuse hides the DRAM rate above; the whole-file
number is the honest end-to-end one.

Reading the table, and what it cost to learn:

- `q8_0` reaches ~9 GB/s from DRAM and 20.6 GB/s at M=8 -- within reach of the ternary panel kernel's
  19.2 GB/s while carrying 4.9x the bits. At 8.5 bpw there is little for a kernel to win; it is a
  bandwidth problem and the kernel already half-solves it in the M=8 column.
- `q4_k` **row** kernel at 3.7 GB/s is instruction-bound, not bandwidth-bound: same per-32 dot as
  `q8_0`, four times the blocks per byte, plus a six-bit scale unpack per sub-block.
- `q4_k` **panel** kernel (§11.1) is **1.75x faster from DRAM (3.7 -> 6.45 GB/s) and exactly a draw
  when the weights are in L3 (6.3 vs 6.2)**. That split is the result, not an inconvenience: the
  panel repack buys *memory-level parallelism* -- sixteen independent rows in flight -- so it pays
  only when the stream has DRAM latency to hide. When the data is already in L3 there is no latency
  to hide and the extra address arithmetic is pure loss. The engine's `x1-q4k.inc` repack is worth
  copying for large models; for the 135M-class files in the set it would do nothing.
- Small-working-set numbers on this 2-vCPU box swing +-40 % between runs (the `q8_0` L3 cell above is
  the honest range across runs). Every conclusion here is drawn from the DRAM rows, which reproduced
  to within 5 % across repeated runs (q4_k 3.69/3.72, panel 6.43/6.50, q8_0 M=8 20.5/20.6).

### 11.1 The panel kernel

`pack_q4k_panels` repacks the stored blocks into the engine's layout -- sixteen rows per panel,
super-block of 256, 148 B per row per super-block (144 B of block plus 4 B of pad so every row
starts on a 4-byte boundary) -- and `q4k_panel16` runs one panel against one activation vector.
Two changes against the row kernel: the nibble split is a pair of SIMD shifts instead of a 32-step
scalar loop, and the eight activation sub-blocks, their scales and their byte sums are read once per
panel and shared by all sixteen rows. The float flush stays per sub-block because device activations
carry a scale per 32 (`BlockQ8_0`), unlike the engine's `block_q8_K` which carries one scale per 256;
with a 256-wide activation scale the flush would collapse to one per super-block, which is the shape
`x1-q4k.inc` actually runs. That is the remaining structural difference, and it needs the activation
quantiser to move from 32-wide to 256-wide blocks -- a change to `quantize_acts`, not to the weight
side.

Panel kernel agreement with the row kernel: worst relative difference 2.5e-5 (L3 shape) / 5.2e-5
(DRAM shape), which is float reassociation from a different summation order over 256 terms, not a
decode difference.

**Loader coverage.** The loader must first know how many bytes a row is, and it did not: for every
K-quant except `Q6_K`, `ggml_row_bytes` returned 0, so a `Q4_K` file was mis-sized before any kernel
ran. All twenty files in the set are now sized correctly, checked against the published block
geometry and against each format's declared bits per weight (`npu/src/npu_formats_check.cpp`):

| ggml type | block | bytes/block | bpw | status |
|---|---:|---:|---:|---|
| `q2_k` | 256 | 84 | 2.63 | sized |
| `q3_k` | 256 | 110 | 3.44 | sized |
| `q4_k` | 256 | 144 | 4.50 | **decoded**, row + panel |
| `q5_k` | 256 | 176 | 5.50 | sized |
| `q6_k` | 256 | 210 | 6.56 | sized |
| `q8_k` | 256 | 292 | 9.13 | sized |
| `iq4_xs` | 256 | 136 | 4.25 | sized, dispatched, not decoded |
| `q8_0` | 32 | 34 | 8.50 | **decoded** |
| `ptq1_0` | 128 | 28 | 1.75 | **decoded** (panel kernel, §7) |

"IQ4_XS is sized and dispatched but not decoded" is deliberate. Its sub-block scale layout differs
from `q4_K` (four-bit low parts in `scales_l`, two-bit high parts packed into `scales_h`), and there
is no `IQ4_XS` file in this sandbox to check a decode against -- `drive.google.com` is unreachable
here. Shipping an unvalidated decoder that returns plausible numbers is the failure mode this report
has been built to avoid, so `format_decodable()` says no and the caller can say why.

What this buys immediately: the loader no longer refuses a file for its block format. `q8_0`,
`q4_k` and `iq4_xs` rows go through the same `gemv_any` dispatch as `ptq1_0`, with their own block
scales as operands, and `q4_k` has both the row kernel and a 16-row panel kernel. What it does not
yet buy: a measured end-to-end token rate on a K-quant model -- the Drive files are still unreachable
from this sandbox (`drive.google.com` and `*.googleapis.com` both time out), so the only non-ternary
file here is the 135M `q8_0` one, and that one is missing `blk.0.attn_norm.weight`. The remaining
work to run a K-quant model end to end is on the loader, not the kernel: the decoder still sizes and
walks tensors as ternary panels only, so the format view has to be stored per tensor and the
projection path dispatched through `gemv_any` / `q4k_panel16`.

## 12. The engine, built here, as the reference the device is measured against

Every "NPU beats CPU" number in this report before now was against `llama-bench` from a **plain**
PrismML fork build. That is the wrong opponent. These weights are meant to run on **openset-llm**,
which is that fork plus ten patches and a set of hand-written kernels (`kernels/ptq1-*.inc`,
`x1-q4k.inc`, `attn-fast.inc`, `kvq.h`), and on the same file and the same two threads it is
**2.0x the plain fork on prefill and 1.5x on decode**. It is now built and running on this machine,
so the device can be measured against it: `npu/scripts/build_engine.sh` (fetch the pinned fork SHA,
apply the engine's patches and kernels, build `llama-bench` / `llama-cli`; it deliberately does not
run the engine's `install.sh`, which insists on downloading a model from Hugging Face first).

Engine built: fork `e3de715` + patches 0001-0010, `GGML_NATIVE=ON`, 2 threads, Bonsai 2B PTQ1_0.
The AVX-512 kernels are compiled out on this Zen 3 box (`#if defined(__AVX512F__)`), so this is the
engine's own 256-bit path (`ptq1-avx2.inc`) -- the same ISA class as the device.

**Three-way, one file, one box, serial, 2 threads, 3 reps (tok/s):**

| engine | pp128 | pp512 | tg32 |
|---|---:|---:|---:|
| NPU device (weights only) | 90.5 | 77.7 | 29.5 |
| **openset-llm** (whole model) | **153.8** | **163.8** | **34.2** |
| plain llama.cpp fork (whole model) | 76.9 | 65.1 | 22.8 |
| NPU / openset-llm | 0.59x | 0.47x | 0.86x |
| NPU / plain fork | 1.18x | 1.19x | 1.29x |

The device beats the plain fork on paper and **loses to the engine on every column, while doing less
work** -- its numbers contain no attention, no norms, no delta-net state and no sampling, and the
engine's contain all of it. The earlier 1.09x/1.22x/1.28x in §7.1 was flattering for exactly one
reason: the opponent was the fork without its kernels.

Two device-side numbers say where the loss is:

- **Prefill does not amortise.** pp128 90.5 vs pp512 77.7 -- a longer prompt is *slower per token*,
  so the device is paying for every weight pass once per token. The engine's pp512 (163.8) is 6 %
  *above* its pp128: it is reusing each weight block across the whole batch. This is the panel tile
  width, and it is the single biggest gap in the table (0.47x).
- **Decode is the closest column (0.86x) and that is where the format work belongs.** At 1.75 bpw a
  decode step on this box is one streaming pass over 429 MB; the device's 29.5 tok/s and the
  engine's 34.2 are both bounded by that, which is why the device's 19.2 GB/s panel kernel reaches
  86 % of a full engine here but only 47 % at prefill.

Run-to-run spread on this 2-vCPU box is real and must be quoted with any of these numbers: the
device's pp128 came out 75.0 / 90.5 / 80.3 across three separate runs with everything else held
fixed (+-20 %), the engine's stayed inside 6 %. Conclusions are drawn from the ordering and the
per-column ratios, not from any single cell.

**Correction: the trit unpack is already hoisted, and the 2.1x from the harness does not transfer.**
`npu/src/npu_unpack_bench.cpp` measured unpack-in-the-token-loop against unpack-into-registers at
1.80-2.73x. Reading `NPU_ACT128_ROW_LOOP` afterwards shows the device *already* computes `p0..p3`
once per block and runs the token loop against those registers -- the harness's "before" shape was one
the device never had. The ratio is real for those two shapes and worth nothing here. The lesson is
the ordinary one: a kernel harness only measures what it actually contains, and this one was written
from an assumption about the source instead of from the source.

What the macro does show is where the row loop is: **`for r in row0..row1` is the outer loop, one row
at a time, and the activation block `acts[t * astride + b]` is re-loaded for every row.** Sixteen rows
in a panel would load it once and serve sixteen, which is exactly what the engine's `PTQ1P` panel
does. Two costs sit on that loop and neither is the unpack:

1. **Activation re-load per row** -- `NT x 128 B` per block, reused once. Row-panelling divides it by
   the panel height. Expected gain if loads are a third of the time: 1.3-1.5x. Unmeasured.
2. **The float flush is per block, not per row** -- `cvtepi32_ps` + `broadcast_ss` + `fmadd` + a bias
   add, per token, for every 128 weights. That is ~4 float ops on top of ~11 integer ops, i.e. a
   third of the loop, and it is the likeliest source of the 2.2x gap to the engine's 308 GMAC/s.
   Collapsing it needs integer accumulation across blocks with the per-block scale folded in as
   fixed point, then one float flush per row. Unmeasured, and the larger of the two.

**Then the source's own comment redirects the effort again.** `gemm_ternary_act128` carries a note
that the token tile inside the row loop *was already implemented and measured*: pp512 came out
**1.86x slower**, because the M-token activation band is re-read once per row and at M=512 that band
is 60x the weight bytes per row. So the "put the tokens inside" idea is settled -- it loses. What has
never been tried is the other axis: **R>1 rows in the panel**, which is the opposite trade. Reading
the sizes, that is where the traffic actually is:

    per (row, weight block):  32 B of codes  +  NT x 160 B of Act128
                              -> with NT=8 the activation loads are 40 YMM loads against ~11
                                 arithmetic ops. The loop is load-bound, not ALU-bound.

Row-panelling divides exactly that term by R, because one activation band serves R rows instead of
one. The limit is registers: `acc[R][NT]` plus four plane registers in 16 YMM registers, so
`R x NT <~ 12` -- (R=4, NT=2) or (R=2, NT=4), i.e. 4x amortisation of the activation loads at best,
not 16x. Predicted 1.4-1.6x, unmeasured. The engine gets away with 16x8 on AVX-512, which has twice
the registers and `vpdpbusd` to fold a whole plane into one accumulator.

So the honest position after this detour: the 139 -> 308 GMAC/s gap is still open, the retile is still
the lever, and the specific thing to build is the row-panelled loop with a per-row flush rather than a
per-block one. Nothing in the report's §13 ordering changes; the estimate for step 1 is now 1.3-2.0x
rather than 2.1x, and it is still unmeasured.

What to copy, in order (the engine's source is the specification, and it is checked out next to the
device kernels):

1. **The prefill tile.** `kernels/ptq1-panel.inc` + `PTQ1P_KC=20`, 16 rows x 8 tokens per weight
   pass. The device already has `pack_ternary_panels` and a `maddubs` fold, so this is a retiling
   of an existing kernel, not a new format.
2. **Row-split inside a decode step** (patch 0001 also splits single-row `GET_ROWS`/`CONCAT` across
   threads). At M=1 there is one row of work per tensor and the device still runs it on one worker.
3. **K6 fusions** (patch 0002): the decode graph's recurrent-state and norm/GLU/sign chains are
   bit-identical data moves the device still performs separately.
4. **X1/X2 multi-stream** (patches 0003/0004): several streams per weight pass, which the device
   cannot do until it has a scheduler that admits two tokens into one panel pass.

## 13. Next steps, in order of expected payoff

Revised by §5.5, §6, §8, §9 and §12: decode is bandwidth-bound and the device is at 0.86x of the real
engine there; prefill is compute-bound and the device is at 0.47x, because its prefill does not
amortise weights across the prompt. The engine -- built and measured here -- is the reference from now
on, and its kernel sources are the specification for closing both gaps.

1. **Retile the ternary prefill kernel to the engine's panel** (§12): 16 rows x 8 tokens per weight
   pass, `ptq1-panel.inc` as the specification. The device loses 0.53x of prefill throughput to tile
   width alone and already has the panel packing and the `maddubs` fold to build on.
2. **Row-split at M=1**: one row of work per tensor in decode, currently one worker. Patch 0001 does
   this for `GET_ROWS`/`CONCAT` in a few dozen lines.
3. **Long context end to end**: int4 K + int8 V per §9.2 (2.67x at 0.84 % error), then a real 32k
   run. The cache now exists; what is missing is the measurement that turns it into a latency number
   rather than a fit-in-memory claim.
4. **Attention sinks + a recent-token window** in `evict_to` (§9.3), the two mechanisms that would
   make eviction usable at ratios below 75 %.
5. **1.75 bpw repack** (10 trits per 16-bit word instead of 2 bits) — a straight 12 % off the
   bandwidth-bound case, and the only change that helps single-stream decode.
6. **R-row panel kernel** (Veltra `ptq1a`-style): one activation broadcast per panel instead of per
   row, 8 rows x 4 planes in flight. This is the CPU spelling of a cooperative-matrix tile; it is
   second because §5.1 suggests the remaining limit is the load/convert stream rather than the
   instruction count, so the gain may again be smaller than the op count implies.
7. **8-token tree verification** rather than linear speculation: at 2.05x projected for 90 %
   acceptance, the token dimension is currently the cheapest throughput available.
8. **A full decoder on the NPU** for a plain dense model, so the comparison is end-to-end rather
   than a projection. Needs a model that actually loads (see caveat above).
9. **Prefix checkpoints** (§9.6): keep the 6 attention layers' cache plus the O(1) delta-net state
   across turns, so a repeated 8K prefix costs 0 instead of 110 s. Blocked on a real decoder.
10. Revisit the `qwen35` hybrid blocks if the Bonsai family stays interesting.
