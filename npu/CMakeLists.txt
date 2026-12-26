cmake_minimum_required(VERSION 3.20)
project(vrooom_npu LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(npu_core STATIC
    src/npu_kernels_zen3.cpp
    src/npu_ternary_zen3.cpp
    src/npu_head_zen3.cpp
    src/npu_tune.cpp
)
target_include_directories(npu_core PUBLIC include)

if(MSVC)
    target_compile_options(npu_core PUBLIC /W4 /O2 /arch:AVX2 /permissive- /Zc:__cplusplus)
    target_compile_definitions(npu_core PUBLIC _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
else()
    target_compile_options(npu_core PUBLIC -Wall -Wextra -O3 -mavx2 -mfma -mf16c)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        # Tune for Zen 3 when building natively for Zen 3 machines
        option(NPU_TUNE_ZEN3 "Pass -march=znver3 instead of generic AVX2+FMA+F16C" OFF)
        if(NPU_TUNE_ZEN3)
            target_compile_options(npu_core PUBLIC -march=znver3)
        endif()
    endif()
    find_package(Threads REQUIRED)
    target_link_libraries(npu_core PUBLIC Threads::Threads)
endif()

add_executable(npu_bench src/npu_bench.cpp)
target_link_libraries(npu_bench PRIVATE npu_core)

# Ternary (PTQ1_0) path against a real .gguf: pack, verify, sweep.
add_executable(npu_ternary_bench src/npu_ternary_bench.cpp)
target_link_libraries(npu_ternary_bench PRIVATE npu_core)

# Device-level benches: speculative/multi-token sweeps, output-head screening, continuous batching.
foreach(bench npu_spec_bench npu_head_bench npu_batch_bench npu_isa_bench npu_prefill_bench npu_topology_bench npu_sched_bench npu_quant_bench npu_kv_bench npu_attn_bench npu_formats_bench npu_formats_check npu_unpack_bench)
    add_executable(${bench} src/${bench}.cpp)
    target_link_libraries(${bench} PRIVATE npu_core)
endforeach()
# native block-format bench: header-only kernels, but it drives the AVX2 dot path and the pool
target_link_libraries(npu_formats_bench PRIVATE npu_core)

# header-only device facade: no extra objects, but it needs the pool/platform headers
target_link_libraries(npu_spec_bench PRIVATE npu_core)
target_link_libraries(npu_batch_bench PRIVATE npu_core)
