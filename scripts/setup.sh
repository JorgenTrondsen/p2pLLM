#!/bin/bash
# scripts/setup.sh: our llama.cpp fork at the commit pinned here, then the build (CUDA; CUDA_ARCH=80 by default, CUDA=OFF
# for CPU only): the engine and its test in build/, the bootstrap, node and client in net/target/release.
set -e
cd "$(dirname "$0")/.."
git submodule update --init --depth 1 third_party/llama.cpp
CUDA=${CUDA:-ON}
ARGS=(-DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=$CUDA)
if [ "$CUDA" = ON ]; then
    ARGS+=(-DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH:-80} -DCMAKE_CUDA_COMPILER=${NVCC:-/usr/local/cuda/bin/nvcc})
fi
cmake -S . -B build "${ARGS[@]}"
cmake --build build -j "$(nproc)"
PATH=$HOME/.cargo/bin:$PATH cargo build --release --manifest-path net/Cargo.toml
