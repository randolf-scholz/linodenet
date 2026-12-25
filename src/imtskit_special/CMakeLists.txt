cmake_minimum_required(VERSION 3.27 FATAL_ERROR)
project(imtskit_special VERSION 0.4.2 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Section: configure user-facing build options.
option(IMTSKIT_SPECIAL_ENABLE_CLANG_TIDY "Run clang-tidy during builds" OFF)
set(
        IMTSKIT_SPECIAL_TORCH_CXX11_ABI
        ""
        CACHE STRING
        "Value of torch.compiled_with_cxx11_abi() (0 or 1)"
)

find_package(Python REQUIRED COMPONENTS Interpreter)
execute_process(
        COMMAND "${Python_EXECUTABLE}" -c "import torch; print(torch.__path__[0])"
        OUTPUT_VARIABLE IMTSKIT_SPECIAL_TORCH_ROOT
        OUTPUT_STRIP_TRAILING_WHITESPACE
        COMMAND_ERROR_IS_FATAL ANY
)

if (IMTSKIT_SPECIAL_TORCH_CXX11_ABI STREQUAL "")
    execute_process(
            COMMAND "${Python_EXECUTABLE}" -c "import torch; print(int(torch.compiled_with_cxx11_abi()))"
            OUTPUT_VARIABLE IMTSKIT_SPECIAL_TORCH_CXX11_ABI
            OUTPUT_STRIP_TRAILING_WHITESPACE
            COMMAND_ERROR_IS_FATAL ANY
    )
endif ()

# Section: declare the source files for the shared extension target.
set(imtskit_special_sources
        csrc/libimtskit_special/singular_triplet.cpp
        csrc/libimtskit_special/spectral_norm.cpp
        csrc/libimtskit_special/ndtri_exp.cpp
        csrc/libimtskit_special/hard_bend.cpp
        csrc/libimtskit_special/gaussian_transport.cpp
)

# Section: define the shared library target built from the custom operator sources.
add_library(imtskit_special SHARED ${imtskit_special_sources})

# Section: apply target-local language, tooling, and linkage settings.
target_compile_features(imtskit_special PRIVATE cxx_std_20)

# GCC 13 falsely reports an overflow in PyTorch's Function::apply vector<bool> bookkeeping.
if (CMAKE_CXX_COMPILER_ID STREQUAL "GNU"
        AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 13
        AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 14)
    target_compile_options(imtskit_special PRIVATE -Wno-stringop-overflow)
endif ()

if (NOT IMTSKIT_SPECIAL_TORCH_CXX11_ABI STREQUAL "")
    if (NOT IMTSKIT_SPECIAL_TORCH_CXX11_ABI MATCHES "^[01]$")
        message(FATAL_ERROR "IMTSKIT_SPECIAL_TORCH_CXX11_ABI must be 0 or 1.")
    endif ()
    target_compile_definitions(
            imtskit_special
            PRIVATE "_GLIBCXX_USE_CXX11_ABI=${IMTSKIT_SPECIAL_TORCH_CXX11_ABI}"
    )
endif ()

if (IMTSKIT_SPECIAL_ENABLE_CLANG_TIDY)
    find_program(CLANG_TIDY NAMES clang-tidy-20 clang-tidy REQUIRED)
    set_property(TARGET imtskit_special PROPERTY CXX_CLANG_TIDY "${CLANG_TIDY}")
endif ()

# The operators only call device-agnostic ATen APIs. find_package(Torch) would require the
# CUDA toolkit for CUDA builds of torch and tie the binary to libtorch_cuda.
target_include_directories(
        imtskit_special SYSTEM
        PRIVATE
        "${IMTSKIT_SPECIAL_TORCH_ROOT}/include"
        "${IMTSKIT_SPECIAL_TORCH_ROOT}/include/torch/csrc/api/include"
)
target_link_libraries(
        imtskit_special
        PRIVATE
        "${IMTSKIT_SPECIAL_TORCH_ROOT}/lib/libtorch_cpu.so"
        "${IMTSKIT_SPECIAL_TORCH_ROOT}/lib/libc10.so"
)

install(TARGETS imtskit_special LIBRARY DESTINATION imtskit_special)
