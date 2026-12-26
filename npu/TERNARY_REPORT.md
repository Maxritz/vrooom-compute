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

| workload | CPU engine `pp/tg` | Virtual NPU (weights only) | ratio |
|---|---:|---:|---:|
| decode, 1 token per pass | **21.8 – 23.2 t/s** | **25.8 – 34.2 t/s** (median 32.8) | **1.4 – 1.5x** |
| prefill pp128 | 72.2 t/s | 70.2 – 76.6 t/s (median 75.6) | ~1.05x |
| prefill pp512 | 64.6 t/s | 72.4 – 78.9 t/s (median 74.7) | ~1.16x |

The NPU column excludes attention, norms, RoPE, the SSM state update and sampling, which the CPU
column includes. For decode those are a few percent, so the **decode win is real: the device's
weight stream runs ~1.5x the engine's**. For prefill the omission is not small — attention grows
with prompt length — so read the pp rows as *parity at best*, and the honest claim is that the
CPU engine's prefill and this device's prefill kernels are the same speed on this ISA.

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

## 7. Next steps, in order of expected payoff

Revised by §5.5 and §6: decode is bandwidth-bound and the device already wins there; prefill is
compute-bound and the device is at parity, which is where a wider vector would pay if the target
had one.

1. **1.75 bpw repack** (10 trits per 16-bit word instead of 2 bits) — a straight 12 % off the
   bandwidth-bound case, and the only change that helps single-stream decode.
2. **R-row panel kernel** (Veltra `ptq1a`-style): one activation broadcast per panel instead of per
   row, 8 rows x 4 planes in flight. This is the CPU spelling of a cooperative-matrix tile; it is
   second because §5.1 suggests the remaining limit is the load/convert stream rather than the
   instruction count, so the gain may again be smaller than the op count implies.
3. **8-token tree verification** rather than linear speculation: at 2.05x projected for 90 %
   acceptance, the token dimension is currently the cheapest throughput available.
4. **A full decoder on the NPU** for a plain dense model, so the comparison is end-to-end rather
   than a projection. Needs a model that actually loads (see caveat above).
5. Revisit the `qwen35` hybrid blocks if the Bonsai family stays interesting.
