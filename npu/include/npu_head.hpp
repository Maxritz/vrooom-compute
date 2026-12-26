#pragma once
// Screened output head.
//
// On a tied-embedding ternary model the LM head is a large slice of the per-token sweep (Bonsai
// 2B: token_embd is 106 MiB of 476 MiB, 22%). Nothing else in the decode step reads that much
// for so little: only a handful of the ~248k logits can win. So the head gets two levels, the
// same shape Veltra uses in production (VELTRA_SCREEN1_K1/K2):
//
//   level 1  every row, a strided preview of its 128-wide blocks  -> coarse score
//   level 2  the shortlist, full dot over all blocks              -> exact logits
//
// Level 1 is an unbiased but noisy estimate of the same linear form, so it can rank rows in the
// wrong order; `LmHeadResult.top1_matches_full` reports how often that happens in practice
// rather than claiming exactness.

#include "npu_ternary.hpp"

#include <cstddef>
#include <cstdint>

namespace npu {

struct HeadScreenConfig {
    std::size_t shortlist      = 4096;  // rows that get the full dot
    std::size_t preview_step   = 8;     // level 1 uses 1/preview_step of the row's 128-wide blocks
    bool        preview_contiguous = true;  // level 1 covers blocks [0, nb/preview_step) contiguously
                                            // instead of every preview_step-th block across the row:
                                            // same byte count, but one cache line per row instead of
                                            // 1/step lines spread over the whole row
    bool        keep_coarse    = true;  // rows outside the shortlist keep their coarse score
                                        // instead of -inf (so a sample can still land there)
};

struct LmHeadResult {
    std::size_t bytes_read  = 0;   // bytes actually streamed
    std::size_t bytes_full  = 0;   // bytes the exact head would have streamed
    std::size_t shortlisted = 0;
    double      coarse_ms   = 0.0; // level-1 strided preview
    double      fine_ms     = 0.0; // level-2 exact dots on the shortlist
};

// Exact head: y[rows] = W * x. Provided as the reference path.
void lm_head_full(const std::uint8_t* codes, const std::uint16_t* scales, const ActQ8& acts,
                  float* logits, std::size_t rows, std::size_t cols,
                  WorkerPool* pool = nullptr) noexcept;

// Screened head. `scratch` must hold `rows` floats for the coarse scores.
LmHeadResult lm_head_screened(const std::uint8_t* codes, const std::uint16_t* scales,
                              const ActQ8& acts, float* logits, std::size_t rows, std::size_t cols,
                              const HeadScreenConfig& cfg, float* scratch,
                              WorkerPool* pool = nullptr) noexcept;

} // namespace npu
