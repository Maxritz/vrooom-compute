#include "npu_formats.hpp"
#include <cstdio>
int main() {
    using namespace npu;
    struct C { GGMLType t; unsigned cols; unsigned expect_row; const char* name; };
    const C cs[] = {
        {GGMLType::Q2_K, 2048, (2048/256)*84, "q2_k"},
        {GGMLType::Q3_K, 2048, (2048/256)*110, "q3_k"},
        {GGMLType::Q4_K, 6144, (6144/256)*144, "q4_k"},
        {GGMLType::Q5_K, 2048, (2048/256)*176, "q5_k"},
        {GGMLType::Q6_K, 2048, (2048/256)*210, "q6_k"},
        {GGMLType::Q8_K, 2048, (2048/256)*292, "q8_k"},
        {GGMLType::IQ4_XS, 2048, (2048/256)*136, "iq4_xs"},
    };
    int bad = 0;
    for (const auto& c : cs) {
        const auto rb = ggml_row_bytes(c.t, c.cols);
        const auto wf = weight_format_of(c.t);
        std::printf("%-7s row %5zu expect %5zu  format=%-8s decodable=%d %s\n", c.name, rb,
                    (std::size_t)c.expect_row, format_info(wf).name, (int)format_decodable(wf),
                    rb == c.expect_row ? "ok" : "MISMATCH");
        bad += rb != c.expect_row;
    }
    // bytes/weight identity: the block geometry has to agree with the published bpw, otherwise a row
    // size that "looks right" is still wrong by a constant factor
    for (WeightFormat f : {WeightFormat::PTQ1_0, WeightFormat::Q8_0, WeightFormat::Q4_K, WeightFormat::IQ4_XS}) {
        const auto i = format_info(f);
        const double bpw = 8.0 * i.bytes / i.elems;
        std::printf("%-7s %.2f bpw (declared %.2f) %s\n", i.name, bpw, i.bpw, std::abs(bpw-i.bpw) < 0.01 ? "ok" : "MISMATCH");
        bad += !(std::abs(bpw - i.bpw) < 0.01);
    }
    std::printf("%s\n", bad ? "FAIL" : "all sizes consistent");
    return bad;
}
