// npu_formats_bench -- the device processing more than one weight format natively.
//
// The point is not "we can run Q8_0". It is that the format stays in the datapath: the payload is
// read packed, the dot is integer, and the block scale is applied once at the end of each block, the
// way block-scaled FP4 is handled in hardware. So this measures, per format, how many MB/s of
// *stored* bytes the device turns into MACs, and what that implies for decode (one token pays for
// every byte) and for prefill (one weight read serves 8 tokens).
//
// Correctness first, and against a reference that shares nothing but the encoded bytes: the bench
// encodes random weights to Q8_0 / Q4_K, decodes them back with a scalar decoder, and compares the
// f32 dot against the kernel's integer dot on the same inputs. A kernel bug cannot hide behind
// quantisation error, because both sides start from the same encoded block.
//
// usage: npu_formats_bench [model.gguf ...]

#include "npu_formats.hpp"
#include "npu_platform.hpp"
#include "npu_pool.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace npu;
using Clock = std::chrono::steady_clock;

namespace {

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

std::uint16_t f32_to_f16(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    const std::uint32_t sign = (u >> 16) & 0x8000u;
    std::int32_t exp = static_cast<std::int32_t>((u >> 23) & 0xFFu) - 127 + 15;
    const std::uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) return static_cast<std::uint16_t>(sign);
    if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7C00u);
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10) | (mant >> 13));
}

// ---- encoders, only so the kernels have known blocks to check against
void encode_q8_0(const float* w, std::size_t n, std::vector<std::uint8_t>& out) {
    out.assign((n / 32) * 34, 0);
    for (std::size_t b = 0; b < n / 32; ++b) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(w[b * 32 + i]));
        const float d = amax > 0.0f ? amax / 127.0f : 0.0f;
        const std::uint16_t dh = f32_to_f16(d);
        std::memcpy(&out[b * 34], &dh, 2);
        for (int i = 0; i < 32; ++i) {
            int q = d > 0.0f ? static_cast<int>(std::lrint(w[b * 32 + i] / d)) : 0;
            q = std::max(-127, std::min(127, q));
            out[b * 34 + 2 + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
        }
    }
}

void pack_scale_min(int j, std::uint8_t* q, std::uint8_t sc, std::uint8_t m) {
    if (j < 4) {
        q[j] = static_cast<std::uint8_t>((q[j] & 0xC0u) | (sc & 63u));
        q[j + 4] = static_cast<std::uint8_t>((q[j + 4] & 0xC0u) | (m & 63u));
    } else {
        q[j - 4] = static_cast<std::uint8_t>((q[j - 4] & 0x3Fu) | ((sc >> 4) << 6));
        q[j] = static_cast<std::uint8_t>((q[j] & 0x3Fu) | ((m >> 4) << 6));
        q[j + 4] = static_cast<std::uint8_t>((sc & 0x0Fu) | ((m & 0x0Fu) << 4));
    }
}

void encode_q4_k(const float* w, std::size_t n, std::vector<std::uint8_t>& out) {
    out.assign((n / 256) * 144, 0);
    for (std::size_t s = 0; s < n / 256; ++s) {
        const float* sb = w + s * 256;
        std::uint8_t* blk = out.data() + s * 144;
        float mx = 0.0f, mn = 0.0f;
        for (int i = 0; i < 256; ++i) {
            mx = std::max(mx, sb[i]);
            mn = std::min(mn, sb[i]);
        }
        const float d = mx > 0.0f ? mx / 15.0f : 0.0f;
        const float dmin = mn < 0.0f ? -mn / 15.0f : 0.0f;
        const std::uint16_t dh = f32_to_f16(d), dmh = f32_to_f16(dmin);
        std::memcpy(blk, &dh, 2);
        std::memcpy(blk + 2, &dmh, 2);
        std::uint8_t* scales = blk + 4;
        std::uint8_t* qs = blk + 16;
        for (int j = 0; j < 8; ++j) {
            const float* sub = sb + j * 32;
            float smx = 0.0f, smn = 0.0f;
            for (int i = 0; i < 32; ++i) {
                smx = std::max(smx, sub[i]);
                smn = std::min(smn, sub[i]);
            }
            int sc = d > 0.0f ? static_cast<int>(std::lrint(smx / d)) : 0;
            int m = dmin > 0.0f ? static_cast<int>(std::lrint(-smn / dmin)) : 0;
            sc = std::max(0, std::min(63, sc));
            m = std::max(0, std::min(63, m));
            pack_scale_min(j, scales, static_cast<std::uint8_t>(sc), static_cast<std::uint8_t>(m));
            const float eff = d * static_cast<float>(sc);
            for (int i = 0; i < 32; ++i) {
                int q = eff > 0.0f
                            ? static_cast<int>(std::lrint((sub[i] + dmin * static_cast<float>(m)) / eff))
                            : 0;
                q = std::max(0, std::min(15, q));
                std::uint8_t& byte = qs[(j / 2) * 32 + i];
                if ((j & 1) == 0) byte = static_cast<std::uint8_t>((byte & 0xF0u) | q);
                else byte = static_cast<std::uint8_t>((byte & 0x0Fu) | (q << 4));
            }
        }
    }
}

// ---- scalar decoders: the reference's only input is the encoded bytes
void decode_q8_0(const std::uint8_t* row, std::size_t n, float* w) {
    for (std::size_t b = 0; b < n / 32; ++b) {
        std::uint16_t dh;
        std::memcpy(&dh, row + b * 34, 2);
        const float d = f16_to_f32(dh);
        for (int i = 0; i < 32; ++i)
            w[b * 32 + i] = d * static_cast<float>(reinterpret_cast<const std::int8_t*>(row + b * 34 + 2)[i]);
    }
}

void decode_q4_k(const std::uint8_t* row, std::size_t n, float* w) {
    for (std::size_t s = 0; s < n / 256; ++s) {
        const std::uint8_t* blk = row + s * 144;
        std::uint16_t dh, dmh;
        std::memcpy(&dh, blk, 2);
        std::memcpy(&dmh, blk + 2, 2);
        const float d = f16_to_f32(dh), dmin = f16_to_f32(dmh);
        for (int j = 0; j < 8; ++j) {
            std::uint8_t sc, m;
            q4k_scale_min(j, blk + 4, &sc, &m);
            const std::uint8_t* half = blk + 16 + (j / 2) * 32;
            for (int i = 0; i < 32; ++i) {
                const int q = (j & 1) ? (half[i] >> 4) : (half[i] & 0x0F);
                w[s * 256 + j * 32 + i] =
                    d * static_cast<float>(sc) * static_cast<float>(q) -
                    dmin * static_cast<float>(m);
            }
        }
    }
}

struct CheckResult { double kernel; double reference; };

CheckResult selfcheck(WeightFormat f, std::size_t cols, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> w(cols);
    for (auto& v : w) v = nd(rng);
    std::vector<std::uint8_t> enc;
    if (f == WeightFormat::Q8_0) encode_q8_0(w.data(), cols, enc);
    else encode_q4_k(w.data(), cols, enc);

    std::vector<float> x(cols);
    for (auto& v : x) v = nd(rng);
    std::vector<BlockQ8_0> acts(cols / 32);
    std::vector<std::int32_t> sums(cols / 32);
    ActQ8 act{acts.data(), sums.data()};
    quantize_acts(x.data(), act, cols);

    const float kernel = dot_row(f, enc.data(), acts.data(), sums.data(), cols);

    std::vector<float> wd(cols);
    if (f == WeightFormat::Q8_0) decode_q8_0(enc.data(), cols, wd.data());
    else decode_q4_k(enc.data(), cols, wd.data());
    double ref = 0.0;
    for (std::size_t i = 0; i < cols; ++i)
        ref += static_cast<double>(wd[i]) * (acts[i / 32].scale * static_cast<float>(acts[i / 32].qs[i % 32]));
    return {kernel, ref};
}

} // namespace

int main(int argc, char** argv) {
    std::printf("== device weight formats: integer dots, native block scales ==\n\n");

    // ---- 1. correctness, against a decoder that only sees the encoded bytes
    std::printf("%-8s %10s %14s %14s %12s\n", "format", "cols", "kernel dot", "reference dot",
                "rel diff");
    std::mt19937 rng(12345);
    bool ok = true;
    for (WeightFormat f : {WeightFormat::Q8_0, WeightFormat::Q4_K}) {
        for (std::size_t cols : {std::size_t(2048), std::size_t(6144)}) {
            const CheckResult r = selfcheck(f, cols, rng);
            const double rel = std::fabs(r.reference) > 1e-9
                                   ? std::fabs(r.kernel - r.reference) / std::fabs(r.reference)
                                   : 0.0;
            std::printf("%-8s %10zu %14.4f %14.4f %11.2e\n", format_info(f).name, cols, r.kernel,
                        r.reference, rel);
            if (rel > 1e-4) ok = false;
        }
    }
    std::printf("%s\n\n", ok ? "kernel matches the reference decode on every case"
                             : "MISMATCH -- kernel disagrees with the decode");

    WorkerPool pool(2, true);

    // ---- 2. format-vs-format streaming rate on one fixed shape, so the numbers do not depend on
    // which files are at hand. Same rows, same activations, same thread count; only the block
    // format of the weights changes.
    {
        const char* rsz = std::getenv("NPU_SYNTH_ROWS");
        const std::size_t rows = rsz ? static_cast<std::size_t>(std::strtoull(rsz, nullptr, 10)) : 2048;
        const std::size_t cols = 6144;
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> src(rows * cols);
        for (auto& v : src) v = nd(rng);
        std::vector<float> x(cols);
        std::vector<std::vector<BlockQ8_0>> acts(8, std::vector<BlockQ8_0>(cols / 32));
        std::vector<std::vector<std::int32_t>> sums(8, std::vector<std::int32_t>(cols / 32));
        for (std::size_t tk = 0; tk < 8; ++tk) {
            for (auto& v : x) v = nd(rng);
            ActQ8 a{acts[tk].data(), sums[tk].data()};
            quantize_acts(x.data(), a, cols);
        }
        std::printf("%-8s %9s %10s %10s %12s %12s\n", "format", "MiB", "M=1 GB/s", "M=8 GB/s",
                    "M=1 tok/s", "M=8 tok/s");
        for (WeightFormat f : {WeightFormat::Q8_0, WeightFormat::Q4_K}) {
            std::vector<std::uint8_t> enc;
            std::vector<float> flat(rows * cols);
            for (std::size_t r = 0; r < rows; ++r)
                std::memcpy(flat.data() + r * cols, src.data() + r * cols, cols * sizeof(float));
            if (f == WeightFormat::Q8_0) encode_q8_0(flat.data(), flat.size(), enc);
            else encode_q4_k(flat.data(), flat.size(), enc);
            const std::size_t rb = format_row_bytes(f, cols);
            const double mib = static_cast<double>(rb * rows) / 1048576.0;
            std::vector<float> y(8 * rows);
            double best1 = 1e30, best8 = 1e30;
            for (int rep = 0; rep < 9; ++rep) {
                Clock::time_point c0 = Clock::now();
                pool.parallel_for(rows, [&](std::size_t b, std::size_t e, WorkerContext&) {
                    for (std::size_t r = b; r < e; ++r)
                        y[r] = dot_row(f, enc.data() + r * rb, acts[0].data(), sums[0].data(), cols);
                });
                best1 = std::min(best1, ms_since(c0));
                c0 = Clock::now();
                pool.parallel_for(rows, [&](std::size_t b, std::size_t e, WorkerContext&) {
                    for (std::size_t r = b; r < e; ++r)
                        for (std::size_t tk = 0; tk < 8; ++tk)
                            y[tk * rows / 8 + (r % (rows / 8))] =
                                dot_row(f, enc.data() + r * rb, acts[tk].data(), sums[tk].data(), cols);
                });
                best8 = std::min(best8, ms_since(c0));
            }
            std::printf("%-8s %9.1f %10.2f %10.2f %12.2f %12.2f\n", format_info(f).name, mib,
                        mib / (best1 * 1e-3) / 1e3, (8.0 * mib) / (best8 * 1e-3) / 1e3, 1e3 / best1,
                        8e3 / best8);
        }
        // panel kernel: same bytes, repacked 16 rows at a time
        {
            std::vector<std::uint8_t> flat;
            std::vector<float> src2(src.begin(), src.end());
            encode_q4_k(src2.data(), src2.size(), flat);
            std::vector<std::uint8_t> pan;
            pack_q4k_panels(flat.data(), rows, cols, pan);
            const std::size_t rb = format_row_bytes(WeightFormat::Q4_K, cols);
            const std::size_t nsb = cols / 256, npan = rows / q4k_panel_rows;
            std::vector<float> yp(rows), yr(rows);
            gemv_q4k_panels(pan.data(), rows, cols, acts[0].data(), sums[0].data(), yp.data());
            float worst = 0.0f;
            for (std::size_t r = 0; r < rows; ++r) {
                yr[r] = dot_row(WeightFormat::Q4_K, flat.data() + r * rb, acts[0].data(),
                                sums[0].data(), cols);
                worst = std::max(worst, std::abs(yp[r] - yr[r]) / std::max(1.0f, std::abs(yr[r])));
            }
            const double mib = static_cast<double>(rb * rows) / 1048576.0;
            double best = 1e30;
            for (int rep = 0; rep < 9; ++rep) {
                Clock::time_point c0 = Clock::now();
                pool.parallel_for(npan, [&](std::size_t b, std::size_t e, WorkerContext&) {
                    for (std::size_t p = b; p < e; ++p)
                        q4k_panel16(pan.data(), npan, nsb, p, acts[0].data(), sums[0].data(),
                                    yp.data());
                });
                best = std::min(best, ms_since(c0));
            }
            std::printf("%-8s %9.1f %10.2f %10s %12.2f %12s   panel kernel, worst rel %.1e\n",
                        "q4_k+", mib, mib / (best * 1e-3) / 1e3, "--", 1e3 / best, "--", worst);
        }
        std::printf("(ptq1_0 for comparison: 19.2 GB/s at M=1 from the panel kernel, TERNARY_REPORT 7.1)\n\n");
    }

    if (argc < 2) {
        std::printf("pass one or more .gguf files to measure their formats\n");
        return ok ? 0 : 1;
    }

    // ---- 2. measure each format actually present in each file
    std::printf("%-38s %-8s %8s %10s %10s %9s %9s\n", "file", "format", "MiB", "M=1 ms", "GB/s",
                "tok/s", "M=8 tok/s");
    for (int ai = 1; ai < argc; ++ai) {
        GGUFModel g;
        if (!g.open(argv[ai])) {
            std::printf("%-38s could not open\n", argv[ai]);
            continue;
        }
        // group the tensors by weight format
        for (WeightFormat f : {WeightFormat::PTQ1_0, WeightFormat::Q8_0, WeightFormat::Q4_K}) {
            std::vector<const GGUFTensor*> tensors;
            std::size_t bytes = 0;
            for (const auto& t : g.tensors()) {
                if (weight_format_of(t.type) != f) continue;
                if (t.dims.size() != 2) continue;
                tensors.push_back(&t);
                bytes += format_row_bytes(f, t.dims[0]) * t.dims[1];
            }
            if (tensors.empty() || f == WeightFormat::PTQ1_0) continue;   // PTQ1 has its own benches

            const std::size_t cols_max = tensors.front()->dims[0];
            for (const auto* t : tensors) (void)t;
            // activations: one set per token, quantised once and reused across every row
            const std::size_t cols = cols_max;
            std::normal_distribution<float> nd(0.0f, 1.0f);
            std::vector<std::vector<BlockQ8_0>> acts(8, std::vector<BlockQ8_0>(cols / 32));
            std::vector<std::vector<std::int32_t>> sums(8, std::vector<std::int32_t>(cols / 32));
            std::vector<float> x(cols);
            for (std::size_t tk = 0; tk < 8; ++tk) {
                for (auto& v : x) v = nd(rng);
                ActQ8 act{acts[tk].data(), sums[tk].data()};
                quantize_acts(x.data(), act, cols);
            }
            std::vector<float> y(8 * 8192);

            double t1 = 0.0, t8 = 0.0;
            for (int rep = 0; rep < 2; ++rep) {
                Clock::time_point c0 = Clock::now();
                for (const auto* t : tensors) {
                    const std::size_t rb = format_row_bytes(f, t->dims[0]);
                    const std::uint8_t* base = static_cast<const std::uint8_t*>(t->data);
                    pool.parallel_for(t->dims[1], [&](std::size_t b, std::size_t e, WorkerContext&) {
                        for (std::size_t r = b; r < e; ++r) {
                            const std::uint8_t* row = base + r * rb;
                            y[r % 8192] = dot_row(f, row, acts[0].data(), sums[0].data(), t->dims[0]);
                        }
                    });
                }
                const double el = ms_since(c0);
                t1 = rep == 0 ? el : std::min(t1, el);

                c0 = Clock::now();
                for (const auto* t : tensors) {
                    const std::size_t rb = format_row_bytes(f, t->dims[0]);
                    const std::uint8_t* base = static_cast<const std::uint8_t*>(t->data);
                    pool.parallel_for(t->dims[1], [&](std::size_t b, std::size_t e, WorkerContext&) {
                        for (std::size_t r = b; r < e; ++r) {
                            const std::uint8_t* row = base + r * rb;
                            for (std::size_t tk = 0; tk < 8; ++tk)
                                y[(tk * 2048) % 8192] =
                                    dot_row(f, row, acts[tk].data(), sums[tk].data(), t->dims[0]);
                        }
                    });
                }
                const double el8 = ms_since(c0);
                t8 = rep == 0 ? el8 : std::min(t8, el8);
            }
            const double mib = static_cast<double>(bytes) / 1048576.0;
            std::printf("%-38s %-8s %8.1f %10.2f %10.2f %9.2f %9.2f\n", g.meta_str("general.name").c_str(),
                        format_info(f).name, mib, t1, mib / (t1 * 1e-3) / 1e3, 1e3 / t1,
                        8e3 / t8);
        }
        g.close();
    }
    std::printf("\nM=1 pays for every stored byte (decode); M=8 reads each weight block once and\n"
                "applies it to eight tokens, which is why the column is not 8x the M=1 cost.\n");
    return ok ? 0 : 1;
}
