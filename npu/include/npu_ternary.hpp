#pragma once
// Ternary (PTQ1_0) data path for the Virtual NPU.
//
// Two facts drive the design, both taken from the on-disk GGML format:
//   * a block is 128 weights held as 24 bytes of base-243 packed trits plus 2 bytes of
//     "high" trits and one fp16 scale -> 1.75 bits per weight;
//   * the trit order inside the block is NOT the natural k order, so a kernel that reads
//     the blocks in place pays for a full transpose on every matvec.
//
// A real NPU driver converts the weight layout once, at load, into whatever the MAC array
// wants and never looks at the file layout again. This does the same: the packer walks the
// blocks once and emits "bit-plane" 2-bit codes, chosen so that the four 32-wide sub-blocks
// that quantized activations need fall out of one shift+mask:
//
//     byte j  ->  bits [0:1] = trit k=j,  [2:3] = k=32+j,  [4:5] = k=64+j,  [6:7] = k=96+j
//
// so sub-block s of a 128-wide block is (v >> 2s) & 3 -- an exact 32-lane code vector with
// no shuffles, no gathers, no tables. Codes are stored biased ({0,1,2} = {-1,0,+1}) so they
// can be the *unsigned* operand of vpmaddubsw, and the bias is removed once per block from
// a per-sub-block sum that is shared by every row of the matrix.

#include "npu_pool.hpp"
#include "npu_kernels.hpp"

#include <cstddef>
#include <cstdint>

namespace npu {

// GGML's on-disk ternary block (ggml.h: GGML_TYPE_PTQ1_0, group of 128).
inline constexpr std::size_t QK_PTQ1_0 = 128;
struct BlockPTQ1_0 {
    std::uint8_t  qs[24];   // 24 bytes, 5 trits each (base-243 "successive decode" packing)
    std::uint8_t  qh[2];    // 2 bytes, 4 trits each
    std::uint16_t d;        // fp16 scale
};
static_assert(sizeof(BlockPTQ1_0) == 28, "GGML PTQ1_0 blocks are 28 bytes");

// Decode one on-disk block to 128 signed trits (-1/0/+1) in natural k order.
void decode_block_ptq1_ref(const BlockPTQ1_0& b, std::int8_t out[QK_PTQ1_0]) noexcept;

// Activation side: Q8_0 blocks (32 weights each) plus, per block, the exact integer sum of
// its 32 quantized values. The sum is what removes the trit bias, and it depends only on
// the activation vector, so it is computed once per token and reused by every row.
struct ActQ8 {
    BlockQ8_0* blocks  = nullptr;   // cols/32 blocks: f32 scale + 32 int8
    std::int32_t* sums = nullptr;   // cols/32 block sums of the 32 int8 values
};

// Quantize x[cols] to Q8_0 and record the per-block sums. cols must be a multiple of 32.
void quantize_acts(const float* x, ActQ8& acts, std::size_t cols) noexcept;

// Bytes one packed 128-wide block-vector of a row occupies (32), i.e. 2 bits per weight.
inline constexpr std::size_t kTernaryPackedBlockBytes = 32;

// Return the number of bytes the packed code panel for rows x cols needs.
std::size_t ternary_packed_bytes(std::size_t rows, std::size_t cols) noexcept;
// Return the number of fp16 scales the packed panel needs.
std::size_t ternary_scale_count(std::size_t rows, std::size_t cols) noexcept;

// Repack `rows` x `cols` ternary weights (GGML blocks, row stride nb) into NPU-native
// bit-plane codes + per-row fp16 scale arrays. Pass nb = cols/128 for a contiguous tensor.
void pack_ternary_panels(const BlockPTQ1_0* src, std::size_t nb,
                         std::uint8_t* codes, std::uint16_t* scales,
                         std::size_t rows, std::size_t cols,
                         WorkerPool* pool = nullptr) noexcept;

// y[rows] = W[rows, cols] * x[cols], W in the packed layout above, x already quantized.
// rows are processed in tiles of 8 (one "wave"; eight int32 accumulator chains line up with
// the 8-wide tile the same way a warp of 8 lanes would on a real device).
void gemv_ternary(const std::uint8_t* codes, const std::uint16_t* scales,
                  const ActQ8& acts, float* y,
                  std::size_t rows, std::size_t cols, WorkerPool* pool = nullptr) noexcept;

// Same product, M activation columns at once: every weight byte is loaded ONCE and
// multiplied against all M tokens before the next block. This is the prompt path and, more
// importantly, the speculative-verify path: a draft of M tokens costs one weight sweep, not M.
// y is laid out y[token * rows + row].
inline constexpr std::size_t kMTokens = 8;      // tokens served per weight pass
void gemm_ternary(const std::uint8_t* codes, const std::uint16_t* scales,
                  const ActQ8* acts, float* y, std::size_t rows, std::size_t cols,
                  std::size_t n_tokens, WorkerPool* pool = nullptr) noexcept;

// ---- per-128 activation quantization (needed to fold four planes into one convert) -----------
//
// The shipped ActQ8 keeps one scale per 32 activations, which forces one convert + one fused
// multiply per 32 weights. Widening the activation group to the ternary block (128 weights) lets
// all four planes share one convert -- and, on a CPU with vpdpbusd, lets four vpdpbusd accumulate
// into one integer register. Both are worth real time only together, so they share a layout.
struct alignas(32) Act128 {
    std::int8_t  q[128];
    float        scale = 0.0f;
    std::int32_t sum   = 0;   // sum of q[], for the {-1} bias the packed codes carry
};

void quantize_acts128(const float* x, Act128* out, std::size_t cols) noexcept;

// y[t * rows + r] = W[r] . x[t], with activations in the Act128 layout. Uses vpdpbusd (DP4A) when
// the CPU has it and the AVX2 vpmaddubsw fold otherwise: one API, two instruction selections,
// picked once at load time. `acts` holds nt * (cols/128) entries, token-major.
// `act_stride` is the number of Act128 entries between tokens (0 = cols/128, the packed case);
// pass a wider stride when activations are quantized once for several column counts.
void gemm_ternary_act128(const std::uint8_t* codes, const std::uint16_t* scales,
                         const Act128* acts, float* y, std::size_t rows, std::size_t cols,
                         std::size_t n_tokens, WorkerPool* pool = nullptr,
                         std::size_t act_stride = 0) noexcept;

// Which instruction the Act128 path will actually use on this CPU ("vpdpbusd" or "vpmaddubsw").
const char* ternary_act128_isa() noexcept;

// A batch of independent matvecs dispatched as ONE device command set: the workers pull
// row tiles across tensor boundaries instead of every tensor paying its own dispatch.
// This is the shape a decoder actually has per token -- a few hundred matvecs back to back.
struct TernaryJob {
    const std::uint8_t*  codes  = nullptr;
    const std::uint16_t* scales = nullptr;
    const ActQ8*         acts   = nullptr;
    float*               y      = nullptr;
    std::size_t          rows   = 0;
    std::size_t          cols   = 0;
};

void gemv_ternary_batch(const TernaryJob* jobs, std::size_t n_jobs, WorkerPool* pool) noexcept;

// Indices [job, row] in the batch's flat row space, so a caller can time or check a job.
void gemv_ternary_rows(const std::uint8_t* codes, const std::uint16_t* scales,
                       const ActQ8& acts, float* y, std::size_t row0, std::size_t row1,
                       std::size_t cols) noexcept;

// Scalar reference: y = W * x with x given as f32 and the weights decoded block by block.
// Used by the tests to prove the packed path is the same function.
void gemv_ternary_ref(const BlockPTQ1_0* W, const float* x, float* y,
                      std::size_t rows, std::size_t cols) noexcept;

} // namespace npu
