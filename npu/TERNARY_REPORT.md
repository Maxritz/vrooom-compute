# Virtual NPU vs CPU on a real ternary model

Target model: **PrismML Ternary-Bonsai-2 2B** (`qwen35` hybrid, 1.75 bpw PTQ1_0, 1.88 G weights).
Host: x86-64 Xeon @ 2.6 GHz, **2 vCPU**, 3.8 GB RAM, Ice Lake (AVX-512 + AVX512-VNNI available).
Everything below is CPU-only, same box, back to back.

---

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

The sweep is the device's only real cost, so everything added since is either "carry more tokens
per sweep" or "carry fewer bytes per token". Each method is a device-side primitive; none of them
knows what a chat message is.

| method | where | measured |
|---|---|---|
| `gemm_ternary`, N tokens per sweep | `npu_ternary.hpp` | 1 token 41.5 ms → 8 tokens 203.6 ms; marginal 23–25 ms/token |
| `ContinuousBatcher` | `npu_batch.hpp`, `npu_batch_bench` | 8 streams vs 1: **1.17×** aggregate (12.5 → 14.6 tok/s) |
| `SweepCost` fit | `npu_batch.hpp` | **base 35.6 ms + 22.4 ms per extra sequence** |
| `lm_head_screened` | `npu_head.hpp`, `npu_head_bench` | 1.12–1.72× on time, but top-1 stops matching |
| `NGramDrafter`, `accept_greedy_prefix`, `speculative_speedup` | `npu_draft.hpp`, `npu_sampling.hpp` | 100 % draft acceptance on a synthetic repeat (best case) |
| `probe`, `tune_prefetch_blocks`, `print_profile` | `npu_tune.hpp` | picks workers + confirms the 192-block prefetch distance |
| `NpuDevice::open/matvec/matvec_multi/lm_head/sweep/sample` | `npu_device.hpp` | 476.3 MiB device image built in 0.245 s |

### 5.1 Multi-token sweeps are the only way up, and they saturate

One sweep carrying N tokens costs 35.6 + 22.4·(N−1) ms; at N = 8 that is 195–204 ms, i.e. the
marginal token is **63 % of the first**, not 10–20 %. Projected against a draft acceptance rate
(`speculative_speedup`): accept 0.5 → 1.07×, 0.7 → 1.32×, 0.9 → 1.61×.

### 5.2 The reason continuous batching gives 1.17× here and 2.93× in Veltra

The same fit explains both. If a sweep were bandwidth-bound, each extra sequence would add ~0 ms
and 8 streams would approach 8×; here it adds 22.4 ms. So:

* 1.88 G ternary MACs in 22.4 ms = **84 G int8-MAC/s**. Two Zen 3 cores running the AVX2 scheme
  (32 int8 MACs per `vpmaddubsw` + `vpmaddwd` pair) top out around 110 G MAC/s, so the kernel is
  already at ~75 % of what this ISA can do arithmetically.
* Crossover: 35.6 ms of bytes vs 22.4 ms of maths per token → **decode stops being bandwidth-bound
  at ≈1.6 tokens per sweep.** Below that, bytes dominate; above it, maths does.

This also re-reads the headline table honestly: the AVX-512+VNNI build's +49 % is not bandwidth,
it is `vpdpbusd` halving the instruction count. Any further single-stream win on this device has to
come from the same direction — fewer instructions per MAC — or from a 1.75 bpw repack for the
bandwidth-bound batch-1 case, not from more rows of prefetch.

### 5.3 Head screening: bytes saved, and where it does and does not pay

`token_embd.weight` is 248 320 × 2048 — only **16 packed blocks per row**. `npu_head_bench`, 8
random activations, shortlist 4096:

| preview | bytes read | ms/token | speedup | top-1 == exact |
|---|---:|---:|---:|---:|
| exact head | 100 % | 8.22 | 1.00× | — |
| contiguous 1/16 | 8 % | 5.52 | 1.49× | 5/8 |
| contiguous 1/8 | 14 % | 8.22 | 1.00× | 2/8 |
| contiguous 1/4 | 27 % | 8.75 | 0.94× | 6/8 |
| strided 1/16 | 8 % | 4.77 | **1.72×** | 5/8 |
| strided 1/8 | 14 % | 7.96 | 1.03× | 5/8 |
| strided 1/4 | 27 % | 9.04 | 0.91× | 7/8 |

Two lessons: level-1 cost is set by **how many cache lines a row's preview touches**, not by how
many bytes it sums (a strided preview of 2 of 16 blocks still walks the row), and with 16 blocks
there is nothing to average over, so the cheap previews rank rows wrongly. The exact head is
therefore the default in `NpuDevice::lm_head`; screening stays as a measured, opt-in path — and it
would need a wider row (a bigger model, or f16 weights) to be a win at all.

## 6. Next steps, in order of expected payoff

Revised by §5.2: the box is compute-bound past one token per sweep, so ordering by "fewer bytes"
is wrong.

1. **Fewer instructions per MAC.** On Zen 3 that means the widest int8 scheme AVX2 offers plus
   folding the four per-block act scales into one (`madd`+`add` in int32, one convert per 128
   weights instead of four). Estimated 10–20 % on the dominant term, and it is the only lever that
   helps at every batch size.
2. **1.75 bpw repack** (10 trits per 16-bit word) to stop paying 21 % extra bytes — this one only
   matters at batch 1, where the sweep is genuinely bandwidth-bound.
3. **8-row panel layout** (`ptq1a`-style) — still the right shape for bandwidth, but §5.2 caps its
   payoff at the batch-1 case; do it after (1).
4. **A full decoder on the NPU** for a plain dense model, so the comparison is end-to-end rather
   than a projection. Needs a model that actually loads (see caveat above).
5. Then revisit the `qwen35` hybrid blocks if the Bonsai family stays interesting.
