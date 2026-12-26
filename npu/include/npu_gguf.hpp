#pragma once
// Minimal read-only GGUF v2/v3 reader for the Virtual NPU.
//
// The NPU does not re-pack a model into its own container: it maps the .gguf that llama.cpp
// and gguf-py already write, reads the tensor directory, and lets the driver convert weight
// layouts in place (see npu_ternary.hpp). That keeps "same file, same weights" true for the
// CPU-vs-NPU comparison, which is the whole point of the exercise.

#include "npu_platform.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace npu {

enum class GGMLType : std::uint32_t {
    F32   = 0,
    F16   = 1,
    Q4_0  = 2,
    Q4_1  = 3,
    Q8_0  = 8,
    Q2_K  = 10,
    Q3_K  = 11,
    Q4_K  = 12,
    Q5_K  = 13,
    Q6_K  = 14,
    Q8_K  = 15,
    IQ4_XS = 23,
    BF16  = 30,
    PTQ1_0 = 143,
};

inline const char* ggml_type_name(GGMLType t) noexcept {
    switch (t) {
        case GGMLType::F32:    return "f32";
        case GGMLType::F16:    return "f16";
        case GGMLType::Q4_0:   return "q4_0";
        case GGMLType::Q4_1:   return "q4_1";
        case GGMLType::Q8_0:   return "q8_0";
        case GGMLType::Q2_K:   return "q2_k";
        case GGMLType::Q3_K:   return "q3_k";
        case GGMLType::Q4_K:   return "q4_k";
        case GGMLType::Q5_K:   return "q5_k";
        case GGMLType::Q6_K:   return "q6_k";
        case GGMLType::Q8_K:   return "q8_k";
        case GGMLType::IQ4_XS: return "iq4_xs";
        case GGMLType::BF16:   return "bf16";
        case GGMLType::PTQ1_0: return "ptq1_0";
    }
    return "?";
}

// Bytes a single row of `cols` elements occupies for a given block type.
inline std::size_t ggml_row_bytes(GGMLType t, std::size_t cols) noexcept {
    switch (t) {
        case GGMLType::F32:    return cols * 4;
        case GGMLType::F16:
        case GGMLType::BF16:   return cols * 2;
        case GGMLType::Q8_0:   return (cols / 32) * 34;
        case GGMLType::Q4_0:   return (cols / 32) * 18;
        case GGMLType::Q4_1:   return (cols / 32) * 20;
        case GGMLType::PTQ1_0: return (cols / 128) * 28;
        case GGMLType::Q2_K:   return (cols / 256) * 84;
        case GGMLType::Q3_K:   return (cols / 256) * 110;
        case GGMLType::Q4_K:   return (cols / 256) * 144;
        case GGMLType::Q5_K:   return (cols / 256) * 176;
        case GGMLType::Q6_K:   return (cols / 256) * 210;
        case GGMLType::Q8_K:   return (cols / 256) * 292;
        case GGMLType::IQ4_XS: return (cols / 256) * 136;
    }
    return 0;
}

struct GGUFTensor {
    std::string       name;
    std::vector<std::uint64_t> dims;   // GGML order: dims[0] is the fastest-moving (row length)
    GGMLType          type = GGMLType::F32;
    std::uint64_t     offset = 0;      // from the start of the data section
    const void*       data = nullptr;  // resolved into the mapping
};

class GGUFModel {
public:
    GGUFModel() = default;
    ~GGUFModel() { close(); }
    GGUFModel(const GGUFModel&) = delete;
    GGUFModel& operator=(const GGUFModel&) = delete;

    bool open(const char* path) noexcept {
        close();
        if (!map_.open_readonly(path)) return false;
        base_ = map_.data();
        size_ = map_.size();
        if (!base_) { close(); return false; }

        const std::uint8_t* p   = base_;
        const std::uint8_t* end = base_ + size_;
        if (size_ < 24 || std::memcmp(p, "GGUF", 4) != 0) return fail();
        p += 4;
        version_ = rd_u32(p, end);
        const std::uint64_t n_tensors = rd_u64(p, end);
        const std::uint64_t n_kv      = rd_u64(p, end);

        for (std::uint64_t i = 0; i < n_kv && p; ++i) {
            std::string key = rd_str(p, end);
            const std::uint32_t type = rd_u32(p, end);
            if (key.rfind("tokenizer.ggml.", 0) == 0) {   // skip the (large) vocab arrays
                if (!skip_value(p, end, type)) return fail();
                continue;
            }
            if (type == 8 /*string*/) {
                meta_str_[key] = rd_str(p, end);
            } else if (type == 4 || type == 5 || type == 10 || type == 11) {
                meta_int_[key] = static_cast<std::int64_t>(type == 10 || type == 11
                                                           ? (type == 10 ? static_cast<std::int64_t>(rd_u64(p, end))
                                                                         : rd_i64(p, end))
                                                           : static_cast<std::int64_t>(type == 4 ? rd_u32(p, end) : rd_i32(p, end)));
            } else if (type == 6 /*f32*/) {
                meta_float_[key] = rd_f32(p, end);
            } else {
                if (!skip_value(p, end, type)) return fail();
            }
        }

        for (std::uint64_t i = 0; i < n_tensors && p; ++i) {
            GGUFTensor t;
            t.name = rd_str(p, end);
            const std::uint32_t nd = rd_u32(p, end);
            if (nd == 0 || nd > 8) return fail();
            t.dims.resize(nd);
            for (std::uint32_t d = 0; d < nd; ++d) t.dims[d] = rd_u64(p, end);
            t.type   = static_cast<GGMLType>(rd_u32(p, end));
            t.offset = rd_u64(p, end);
            index_[t.name] = tensors_.size();
            tensors_.push_back(std::move(t));
        }
        if (!p) return fail();

        const std::uint64_t align = 32;
        data_start_ = static_cast<std::size_t>(p - base_);
        data_start_ = (data_start_ + align - 1) / align * align;
        for (auto& t : tensors_)
            t.data = base_ + data_start_ + t.offset;
        return true;
    }

    void close() noexcept {
        map_.close();
        base_ = nullptr; size_ = 0;
        tensors_.clear(); index_.clear(); meta_str_.clear(); meta_int_.clear(); meta_float_.clear();
    }

    const GGUFTensor* tensor(const std::string& name) const noexcept {
        auto it = index_.find(name);
        return it == index_.end() ? nullptr : &tensors_[it->second];
    }
    const std::vector<GGUFTensor>& tensors() const noexcept { return tensors_; }
    std::int64_t     meta_int(const std::string& k, std::int64_t def = 0) const noexcept {
        auto it = meta_int_.find(k);
        return it == meta_int_.end() ? def : it->second;
    }
    const std::string& meta_str(const std::string& k) const noexcept {
        static const std::string empty;
        auto it = meta_str_.find(k);
        return it == meta_str_.end() ? empty : it->second;
    }
    float meta_float(const std::string& k, float def = 0.0f) const noexcept {
        auto it = meta_float_.find(k);
        return it == meta_float_.end() ? def : it->second;
    }
    std::uint32_t version() const noexcept { return version_; }
    std::size_t   file_size() const noexcept { return size_; }
    std::size_t   data_start() const noexcept { return data_start_; }

private:
    bool fail() noexcept { close(); return false; }

    static std::uint32_t rd_u32(const std::uint8_t*& p, const std::uint8_t* end) noexcept {
        std::uint32_t v = 0;
        if (!p || static_cast<std::size_t>(end - p) < 4) { p = nullptr; return 0; }
        std::memcpy(&v, p, 4); p += 4; return v;
    }
    static std::int32_t rd_i32(const std::uint8_t*& p, const std::uint8_t* end) noexcept {
        std::int32_t v = 0;
        if (!p || static_cast<std::size_t>(end - p) < 4) { p = nullptr; return 0; }
        std::memcpy(&v, p, 4); p += 4; return v;
    }
    static std::uint64_t rd_u64(const std::uint8_t*& p, const std::uint8_t* end) noexcept {
        std::uint64_t v = 0;
        if (!p || static_cast<std::size_t>(end - p) < 8) { p = nullptr; return 0; }
        std::memcpy(&v, p, 8); p += 8; return v;
    }
    static std::int64_t rd_i64(const std::uint8_t*& p, const std::uint8_t* end) noexcept {
        std::int64_t v = 0;
        if (!p || static_cast<std::size_t>(end - p) < 8) { p = nullptr; return 0; }
        std::memcpy(&v, p, 8); p += 8; return v;
    }
    static float rd_f32(const std::uint8_t*& p, const std::uint8_t* end) noexcept {
        float v = 0.0f;
        if (!p || static_cast<std::size_t>(end - p) < 4) { p = nullptr; return 0; }
        std::memcpy(&v, p, 4); p += 4; return v;
    }
    static std::string rd_str(const std::uint8_t*& p, const std::uint8_t* end) noexcept {
        const std::uint64_t n = rd_u64(p, end);
        if (!p || static_cast<std::uint64_t>(end - p) < n) { p = nullptr; return {}; }
        std::string s(reinterpret_cast<const char*>(p), static_cast<std::size_t>(n));
        p += n;
        return s;
    }
    static bool skip_value(const std::uint8_t*& p, const std::uint8_t* end, std::uint32_t type) noexcept {
        switch (type) {
            case 0: case 1: case 7: p += 1; break;                 // u8, i8, bool
            case 2: case 3:         p += 2; break;                 // u16, i16
            case 4: case 5: case 6: p += 4; break;                 // u32, i32, f32
            case 10: case 11: case 12: p += 8; break;              // u64, i64, f64
            case 8: { (void) rd_str(p, end); break; }
            case 9: {
                const std::uint32_t et = rd_u32(p, end);
                const std::uint64_t n  = rd_u64(p, end);
                for (std::uint64_t i = 0; i < n && p; ++i)
                    if (!skip_value(p, end, et)) { p = nullptr; break; }
                break;
            }
            default: p = nullptr; return false;
        }
        return p != nullptr && p <= end;
    }

    MappedFile          map_;
    const std::uint8_t* base_ = nullptr;
    std::size_t      size_ = 0;
    std::size_t      data_start_ = 0;
    std::uint32_t    version_ = 0;
    std::vector<GGUFTensor> tensors_;
    std::unordered_map<std::string, std::size_t> index_;
    std::unordered_map<std::string, std::string>  meta_str_;
    std::unordered_map<std::string, std::int64_t> meta_int_;
    std::unordered_map<std::string, float>        meta_float_;
};

} // namespace npu
