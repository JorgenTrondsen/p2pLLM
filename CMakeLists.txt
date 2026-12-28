cmake_minimum_required(VERSION 3.14)
project(p2pllm C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# llama.cpp with our changes: the library only
set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
add_subdirectory(third_party/llama.cpp)

add_executable(p2p-test node/test.cpp)
target_link_libraries(p2p-test PRIVATE llama)
target_include_directories(p2p-test PRIVATE third_party/llama.cpp/src)     # llama-ext.h: llama.cpp's experimental API

# the engine the Rust node links (net/): a C API over llama.cpp
add_library(p2p-engine SHARED node/engine.cpp)
target_link_libraries(p2p-engine PRIVATE llama)
target_include_directories(p2p-engine PUBLIC node PRIVATE third_party/llama.cpp/src)

# what a drafter learns from: a model's own answers (train/)
add_executable(p2p-record train/record.cpp)
target_link_libraries(p2p-record PRIVATE llama)
target_include_directories(p2p-record PRIVATE third_party/llama.cpp/src)
