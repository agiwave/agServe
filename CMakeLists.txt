cmake_minimum_required(VERSION 3.24)

project(agServe VERSION 0.2.0 DESCRIPTION "Cross-platform LLM inference engine powered solely by AgCompute" LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)

option(AGSERVE_BUILD_TESTS "Build agServe tests" ON)

# ---------------------------------------------------------------------------
# AgCompute (the only compute backend)
# ---------------------------------------------------------------------------
set(AGSERVE_AGCOMPUTE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../agCompute" CACHE PATH "Path to agCompute source tree")
set(AGSERVE_AGCOMPUTE_LIBDIR "${AGSERVE_AGCOMPUTE_DIR}/build/lib" CACHE PATH "Path to agCompute built libraries")

if(NOT EXISTS "${AGSERVE_AGCOMPUTE_DIR}/include/ace.h")
    message(FATAL_ERROR "agCompute not found at ${AGSERVE_AGCOMPUTE_DIR} (missing include/ace.h)")
endif()
if(NOT EXISTS "${AGSERVE_AGCOMPUTE_LIBDIR}/libace_core.so")
    message(FATAL_ERROR "agCompute libraries not found at ${AGSERVE_AGCOMPUTE_LIBDIR} (build agCompute first)")
endif()

add_library(agserve_ace_core SHARED IMPORTED)
set_target_properties(agserve_ace_core PROPERTIES
    IMPORTED_LOCATION "${AGSERVE_AGCOMPUTE_LIBDIR}/libace_core.so"
    INTERFACE_INCLUDE_DIRECTORIES "${AGSERVE_AGCOMPUTE_DIR}/include"
)
add_library(agserve_ace_headers INTERFACE)
target_include_directories(agserve_ace_headers INTERFACE "${AGSERVE_AGCOMPUTE_DIR}/include")
target_link_libraries(agserve_ace_headers INTERFACE agserve_ace_core)

# Make backend plugins visible to the ACE runtime in build/lib.
file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
set(_ace_backend_libs
    libace_be_cpu.so
    libace_be_cuda.so
    libace_be_hip.so
    libace_be_opencl.so
    libace_be_vulkan.so
)
foreach(_lib_name IN LISTS _ace_backend_libs)
    # agCompute's backend libraries are versioned symlinks
    # (libace_be_X.so -> libace_be_X.so.1 -> .so.1.0.0).
    # get_filename_component(REALPATH) resolves the chain to the real
    # file; copying the symlink itself would produce a dangling link and
    # dlopen() would silently fall back to a stale copy next to agserve.
    get_filename_component(_lib_real "${AGSERVE_AGCOMPUTE_LIBDIR}/${_lib_name}" REALPATH)
    if(NOT EXISTS "${_lib_real}")
        message(FATAL_ERROR "agCompute backend ${_lib_name} not found (build agCompute first)")
    endif()
    file(COPY_FILE "${_lib_real}" "${CMAKE_BINARY_DIR}/lib/${_lib_name}" ONLY_IF_DIFFERENT)
endforeach()

set(CMAKE_BUILD_RPATH "${AGSERVE_AGCOMPUTE_LIBDIR};${CMAKE_BINARY_DIR}/lib")
set(CMAKE_INSTALL_RPATH "$ORIGIN/../lib")
set(CMAKE_SKIP_BUILD_RPATH OFF)

# ---------------------------------------------------------------------------
# Core: pure interfaces + self-registration mechanism
# ---------------------------------------------------------------------------
add_library(agserve_core STATIC
    core/src/module_registry.cpp
)
set_target_properties(agserve_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(agserve_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/core/include"
)
target_compile_options(agserve_core PRIVATE -Wall -Wextra -Wpedantic)

# ---------------------------------------------------------------------------
# Modules: one directory per industry-aligned compute module, self-registered
# ---------------------------------------------------------------------------
set(AGSERVE_MODULE_SOURCES
    modules/gemm/gemm_module.cpp
    modules/embedding/embedding_module.cpp
    modules/rmsnorm/rmsnorm_module.cpp
    modules/rope/rope_module.cpp
    modules/attention/attention_module.cpp
    modules/feed_forward/feed_forward_module.cpp
    modules/elementwise/elementwise_module.cpp
    modules/hyper_connection/hyper_connection_module.cpp
    modules/gated_deltanet/gated_deltanet_module.cpp
    modules/sparse_attention/sparse_attention_module.cpp
    modules/mixture_of_experts/mixture_of_experts_module.cpp
    modules/per_layer_embedding/per_layer_embedding_module.cpp
    modules/dflash2/dflash2_module.cpp
    modules/vision/vision_module.cpp
)

add_library(agserve_modules STATIC ${AGSERVE_MODULE_SOURCES})
set_target_properties(agserve_modules PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(agserve_modules PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/core/include"
)
target_link_libraries(agserve_modules PUBLIC agserve_core PRIVATE agserve_ace_core)
target_compile_options(agserve_modules PRIVATE -Wall -Wextra)

# ---------------------------------------------------------------------------
# Runtime: engine, GGUF loader, tokenizer, paged KV cache, scheduler, multi-device
# ---------------------------------------------------------------------------
add_library(agserve_runtime SHARED
    runtime/src/ace_context.cpp
    runtime/src/gguf.cpp
    runtime/src/tokenizer.cpp
    runtime/src/model.cpp
    runtime/src/kv_cache.cpp
    runtime/src/sampler.cpp
    runtime/src/engine.cpp
    runtime/src/qwen4.cpp
    runtime/src/qwen4_exec.cpp
    runtime/src/dflash2.cpp
    runtime/src/vision.cpp
    runtime/src/stb_image_impl.cpp
)
target_include_directories(agserve_runtime PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/core/include"
)
target_link_libraries(agserve_runtime
    PUBLIC agserve_core
    PRIVATE agserve_ace_core
    PRIVATE $<LINK_LIBRARY:WHOLE_ARCHIVE,agserve_modules>
)
target_compile_options(agserve_runtime PRIVATE -Wall -Wextra)

# ---------------------------------------------------------------------------
# Applications
# ---------------------------------------------------------------------------
add_subdirectory(apps/cli)
add_subdirectory(apps/server)

# Qwen4 numerical verification harness.
add_executable(q4_verify tools/q4_verify.cpp)
target_include_directories(q4_verify PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/src"
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/core/include"
)
target_link_libraries(q4_verify PRIVATE agserve_runtime agserve_ace_headers)

# Qwen4 engine throughput benchmark (prefill/decode tok/s vs concurrency).
add_executable(q4_bench tools/q4_bench.cpp)
target_include_directories(q4_bench PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/core/include"
)
target_link_libraries(q4_bench PRIVATE agserve_runtime agserve_ace_headers)

# Kernel launch overhead microbenchmark (sync vs async fast-stream path).
add_executable(q4_launchbench tools/q4_launchbench.cpp)
target_include_directories(q4_launchbench PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/src"
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/core/include"
)
target_link_libraries(q4_launchbench PRIVATE agserve_runtime agserve_ace_headers)

# Per-module kernel bench (Qwen4 decode/prefill shapes, synthetic weights).
add_executable(q4_modbench tools/q4_modbench.cpp)
target_include_directories(q4_modbench PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/src"
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/core/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/modules/gemm"
    "${CMAKE_CURRENT_SOURCE_DIR}/modules/mixture_of_experts"
)
target_link_libraries(q4_modbench PRIVATE agserve_runtime agserve_ace_headers)

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
if(AGSERVE_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
