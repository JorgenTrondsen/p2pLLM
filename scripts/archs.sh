#!/bin/bash
# archs.sh [DIR]: p2p-test on a tiny random model of every architecture llama.cpp's own tests can make one of (built for
# the CPU in DIR, default build-archs): which can be held in ranges of layers, which take draft trees. Results in
# DIR/archs.txt, a line a model, and counted.
set -e
cd "$(dirname "$0")/.."
D=${1:-build-archs}
cmake -S third_party/llama.cpp -B "$D" -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_TOOLS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF > /dev/null
cmake --build "$D" --target test-llama-archs -j "$(nproc)" > /dev/null
mkdir -p "$D/models"
"$D/bin/test-llama-archs" -o "$D/models" > /dev/null 2>&1
export CUDA_VISIBLE_DEVICES=
for m in "$D"/models/*.gguf; do
    echo "$(basename "$m" .gguf): $(build/p2p-test "$m" 2> /dev/null || true)"
done | tee "$D/archs.txt"
for w in "the same bit for bit" refused DIFFERENT "; trees" "no tree passes"; do echo "$(grep -c "$w" "$D/archs.txt") $w"; done
