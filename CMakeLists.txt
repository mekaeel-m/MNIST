cmake_minimum_required(VERSION 3.16)
project(mnist_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Enable AVX2 + FMA when available (GCC/Clang only; MSVC uses /arch:AVX2).
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(-mavx2 -mfma -O3)
elseif(MSVC)
    add_compile_options(/arch:AVX2 /O2)
endif()

# ---------- Engine library --------------------------------------------------
add_library(mnist_engine
    src/data.cpp
    src/layers.cpp
    src/kernels_naive.cpp
    src/kernels_avx2.cpp
    src/optimizer.cpp
    src/model.cpp
)
target_include_directories(mnist_engine PUBLIC include)

# ---------- Executables -----------------------------------------------------
add_executable(mnist_train src/train_main.cpp)
target_link_libraries(mnist_train PRIVATE mnist_engine)

add_executable(mnist_infer src/infer_main.cpp)
target_link_libraries(mnist_infer PRIVATE mnist_engine)

# One-off helper: extract a single MNIST image as a binary PGM (P5).
add_executable(idx_to_pgm scripts/idx_to_pgm.cpp)

# ---------- Benchmark -------------------------------------------------------
add_executable(bench_matmul bench/bench_matmul.cpp)
target_link_libraries(bench_matmul PRIVATE mnist_engine)

# ---------- Tests (GoogleTest via FetchContent) -----------------------------
include(FetchContent)
FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG        v1.14.0
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

enable_testing()

add_executable(mnist_tests
    tests/test_tensor.cpp
    tests/test_kernels.cpp
    tests/test_layers.cpp
    tests/test_gradcheck.cpp
    tests/test_data.cpp
)
target_link_libraries(mnist_tests PRIVATE mnist_engine GTest::gtest_main)

include(GoogleTest)
gtest_discover_tests(mnist_tests)
