# Pin both the C ABI and the implementation. Windows bundles the matched
# official DLLs, Android builds the same revision with the project's NDK.
include(FetchContent)
if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()
set(LLAMA_REVISION "7b923e60af99239b876f33c192b736623ab573cf")
set(LLAMA_ARCHIVE_SHA256 "f9de435f3b356d0be32198a3db551c100dcf2f6a4c85afb9c0f69a986a422fc0")
set(llama_url "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/${LLAMA_REVISION}")
set(local_archive "${CMAKE_CURRENT_LIST_DIR}/../.runtime/llama/llama-v1.2.0.tar.gz")
if(EXISTS "${local_archive}")
    set(llama_url "${local_archive}")
endif()
FetchContent_Declare(stella_llama
    URL "${llama_url}" URL_HASH "SHA256=${LLAMA_ARCHIVE_SHA256}"
    SOURCE_SUBDIR stella-headers-only
    TLS_VERIFY ON)
FetchContent_MakeAvailable(stella_llama)

function(stella_llama_headers target)
    target_include_directories(${target} SYSTEM PRIVATE "${stella_llama_SOURCE_DIR}/include"
        "${stella_llama_SOURCE_DIR}/ggml/include")
    target_sources(${target} PRIVATE "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/llama_session.cpp")
endfunction()

if(ANDROID)
    set_property(GLOBAL APPEND PROPERTY JOB_POOLS llama_build=3)
    set(CMAKE_JOB_POOL_COMPILE llama_build)
    set(BUILD_SHARED_LIBS ON CACHE BOOL "" FORCE)
    foreach(option IN ITEMS LLAMA_BUILD_COMMON LLAMA_BUILD_TESTS LLAMA_BUILD_TOOLS LLAMA_BUILD_EXAMPLES
            LLAMA_BUILD_SERVER LLAMA_BUILD_APP LLAMA_BUILD_UI LLAMA_BUILD_MTMD LLAMA_OPENSSL
            LLAMA_SUBPROCESS LLAMA_CONNECT GGML_NATIVE GGML_OPENMP GGML_RPC GGML_LLAMAFILE)
        set(${option} OFF CACHE BOOL "" FORCE)
    endforeach()
    set(GGML_BACKEND_DL ON CACHE BOOL "" FORCE)
    set(GGML_CPU_ALL_VARIANTS ON CACHE BOOL "" FORCE)
    if(GGML_VULKAN)
        # The NDK ships the C headers but not Vulkan-Hpp. Keep the C and C++
        # headers together and use only the NDK loader at link time.
        set(vk_archive "${CMAKE_CURRENT_LIST_DIR}/../.runtime/llama/vk/vulkan-headers-v1.4.372.tar.gz")
        if(NOT EXISTS "${vk_archive}")
            set(vk_archive "https://codeload.github.com/KhronosGroup/Vulkan-Headers/tar.gz/refs/tags/v1.4.372")
        endif()
        FetchContent_Declare(stella_vk_headers URL "${vk_archive}"
            URL_HASH SHA256=836b7b577972bbc7b263a0f42471dae3763f73b1c9936c07995abf53daaaa182
            SOURCE_SUBDIR stella-headers-only TLS_VERIFY ON)
        FetchContent_MakeAvailable(stella_vk_headers)
        set(Vulkan_INCLUDE_DIR "${stella_vk_headers_SOURCE_DIR}/include" CACHE PATH "" FORCE)
        find_library(Vulkan_LIBRARY vulkan REQUIRED)
        set(GGML_VULKAN_SHADERC_SHARED OFF CACHE BOOL "" FORCE)
    endif()
    # Smaller unity batches keep parallel NDK builds usable on 16 GiB hosts.
    add_subdirectory("${stella_llama_SOURCE_DIR}" "${stella_llama_BINARY_DIR}")
    set_target_properties(llama PROPERTIES UNITY_BUILD_BATCH_SIZE 6)
    foreach(component IN ITEMS ggml ggml-base llama)
        set_property(TARGET ${component} PROPERTY VERSION)
        set_property(TARGET ${component} PROPERTY SOVERSION)
    endforeach()
    stella_llama_headers(stellalink)
    target_link_libraries(stellalink PRIVATE dl)
    add_dependencies(stellalink llama)
    if(TARGET ggml-vulkan)
        add_dependencies(stellalink ggml-vulkan)
    endif()
endif()
