cmake_minimum_required(VERSION 3.22)
project(stella_windows LANGUAGES CXX)
if(NOT WIN32 OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8 OR NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    message(FATAL_ERROR "Use LLVM-MinGW for Windows x64 (UCRT)")
endif()
set(ENGINE "${CMAKE_CURRENT_SOURCE_DIR}/../../engine")
set(VK_HEADERS "" CACHE PATH "Include directory with vulkan and vk_video")
find_program(STELLA_GLSLC NAMES glslc glslc.exe REQUIRED)
if(NOT EXISTS "${VK_HEADERS}/vulkan/vulkan.h")
    message(FATAL_ERROR "Pass -DVK_HEADERS=<Vulkan SDK or NDK sysroot include directory>")
endif()
# Copy just Vulkan headers when using a mobile SDK. Android libc headers
# must not shadow the Windows UCRT.
file(COPY "${VK_HEADERS}/vulkan" "${VK_HEADERS}/vk_video" DESTINATION "${CMAKE_CURRENT_BINARY_DIR}/include")
function(stella_shader variant target)
    set(dst "${CMAKE_CURRENT_BINARY_DIR}/stella_${variant}.spv.h")
    add_custom_command(OUTPUT "${dst}"
        COMMAND "${STELLA_GLSLC}" --target-env=${target} ${ARGN} -O -mfmt=num "${ENGINE}/dense.comp" -o "${dst}"
        DEPENDS "${ENGINE}/dense.comp" "${ENGINE}/dense_lut.h" VERBATIM)
    target_sources(stella_native PRIVATE "${dst}")
endfunction()
set(CORE platform.cpp ${ENGINE}/gguf.cpp ${ENGINE}/token.cpp ${ENGINE}/formats.cpp ${ENGINE}/math.cpp
    ${ENGINE}/generation.cpp ${ENGINE}/q4_layout.cpp ${ENGINE}/q4_engine.cpp)
add_library(stella_native SHARED bridge.cpp ${CORE} ${ENGINE}/vk_context.cpp ${ENGINE}/dense.cpp
    ${ENGINE}/delta.cpp ${ENGINE}/engine.cpp)
include("${ENGINE}/llama.cmake")
stella_llama_headers(stella_native)
get_filename_component(CLANG_BIN "${CMAKE_CXX_COMPILER}" DIRECTORY)
find_program(STELLA_PTX_CLANG NAMES clang.exe clang HINTS "${CLANG_BIN}" REQUIRED)
set(PTX "${CMAKE_CURRENT_BINARY_DIR}/cuda_kernels.ptx")
add_custom_command(OUTPUT "${PTX}.h"
    BYPRODUCTS "${PTX}"
    COMMAND "${STELLA_PTX_CLANG}" -x cuda --cuda-device-only --cuda-gpu-arch=sm_75
        -nocudainc -nocudalib -std=c++17 -O3 -ffp-contract=fast -Xclang -target-feature -Xclang +ptx65 -S "-I${ENGINE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/cuda_kernels.cu" -o "${PTX}"
    COMMAND "${CMAKE_COMMAND}" "-DSOURCE=${PTX}" "-DDEST=${PTX}.h" -P "${CMAKE_CURRENT_SOURCE_DIR}/embed_ptx.cmake"
    DEPENDS cuda_kernels.cu cuda_quant.cuh embed_ptx.cmake "${ENGINE}/tensor_types.def" "${ENGINE}/dense_lut.h" VERBATIM)
target_sources(stella_native PRIVATE cuda.cpp "${PTX}.h")
target_compile_definitions(stella_native PRIVATE STELLA_CUDA=1)
add_executable(stella_q4_check EXCLUDE_FROM_ALL ${CORE} ${ENGINE}/q4_probe.cpp)
stella_shader(dense vulkan1.3)
stella_shader(shared vulkan1.3 -DPORTABLE=1)
stella_shader(basic vulkan1.1 -DPORTABLE=1 -DBASIC_DOT=1)
foreach(binary IN ITEMS stella_native stella_q4_check)
    target_include_directories(${binary} PRIVATE "${CMAKE_CURRENT_BINARY_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}")
    # Keep engine/math.h out of libc++'s system header lookup.
    target_compile_options(${binary} PRIVATE "-iquote${ENGINE}")
    target_compile_definitions(${binary} PRIVATE VK_NO_PROTOTYPES NOMINMAX WIN32_LEAN_AND_MEAN _WIN32_WINNT=0x0A00)
    target_compile_options(${binary} PRIVATE -O3 -mavx2 -mf16c -mfma -ffp-contract=fast -Wall -Wextra -Werror=return-type)
    target_link_options(${binary} PRIVATE -static -Wl,--dynamicbase,--nxcompat,--high-entropy-va)
    target_link_libraries(${binary} PRIVATE ole32)
    set_target_properties(${binary} PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON PREFIX "")
endforeach()
