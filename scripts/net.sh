#!/bin/bash
# net.sh MODEL CUTS LOG [CLIENT ARGS...]: a p2p-bootstrap (port 4001) with the ranges CUTS makes ("1,2,3": [0,1) [1,2) [2,3)
# [3,n); "": one), a p2p-node for each (node k: port 4101 + k, GPU k % GPUs), then p2p-client (port 4100); all stopped
# after. Every link: 5 ms one way, 150 Mbit/s (MS=, MBPS=; scripts/link.c). Logs: LOG.bootstrap.log, LOG.node<k>.log.
#   NODES=n: so many nodes, not one a range. READY=1: the client waits until all have their layers loaded, not just a path
#   FIXED=1: node k asks for range k % ranges, instead of where it's most useful
#   NODE_ARGS: more p2p-node options. PROMPTS=file: the client once a line, that line its prompt (\n escaped)
#   HURT="KILL 1 AFTER": s after the first path is picked, a signal to its nodes at these places (0,2 or head), in the
#     middle of the answer: KILL, STOP (it hangs) or INT (it leaves); LATER=n: then n more nodes join
#   AT=file: lines "k x y" (c: the client, b: the bootstrap), ms apart: unequal delays, only to see which nodes are picked
#   BLOCK="1-2 c-3": pairs that can't link directly, as behind NATs that hole punching can't cross
#   MEM_OUT=file: a line a node: its layers, peak GPU memory while the client ran, host memory
cd "$(dirname "$0")/.."
B=${BIN:-net/target/release}
M=$1; CUTS=$2; LOG=$3; shift 3
ID=$(basename "$M" .gguf)
LAYERS=$(PYTHONPATH=third_party/llama.cpp/gguf-py ${PY:-.venv/bin/python} -c '
import sys
from gguf import GGUFReader
r = GGUFReader(sys.argv[1])
f = {k: v for k, v in r.fields.items()}
arch = bytes(f["general.architecture"].parts[-1]).decode()
val = lambda k: int(f[k].parts[-1][0]) if k in f else 0
print(val(arch + ".block_count") - val(arch + ".nextn_predict_layers"))' "$M") || exit 1
IFS=, read -ra edges <<< "0${CUTS:+,$CUTS},$LAYERS"
ranges=$((${#edges[@]} - 1)); n=${NODES:-$ranges}; gpus=$(nvidia-smi -L | wc -l)
gcc -O2 -shared -fPIC -o build/link.so scripts/link.c -ldl -lm || exit 1
port() { case $1 in b) echo 4001;; c) echo 4100;; *) echo $((4101 + $1));; esac; }
rm -f "$LOG".{at,client.out,bootstrap.log} "$LOG".node*.log
[ -n "$AT" ] && while read -r k x y; do echo "$(port "$k") $x $y"; done < "$AT" > "$LOG.at"
far() {                                        # env for peer $1 (k, b or c): its link, its place, the ports it can't reach
    local ports=""
    for b in $BLOCK; do
        IFS=- read -r x y <<< "$b"
        [ "$x" = "$1" ] && ports+="$(port "$y"),"; [ "$y" = "$1" ] && ports+="$(port "$x"),"
    done
    echo "LD_PRELOAD=$PWD/build/link.so LINK_MS=${MS:-5} LINK_MBPS=${MBPS:-150} LINK_PORT=$(port "$1") ${AT:+LINK_AT=$LOG.at} ${ports:+LINK_BLOCK=$ports}"
}
client() { env $(far c) $B/p2p-client --bootstrap "$BOOT" --model "$ID" --ip 127.0.0.1 --port 4100 "$@"; }
start_node() {
    CUDA_VISIBLE_DEVICES=$(($1 % gpus)) env $(far "$1") $B/p2p-node --bootstrap "$BOOT" --model "$M" --model-id "$ID" --ip 127.0.0.1 \
        --port "$(port "$1")" ${FIXED:+--layers ${edges[$(($1 % ranges))]},${edges[$(($1 % ranges + 1))]}} ${NODE_ARGS} > "$LOG.node$1.log" 2>&1 &
    pids[$1]=$!
}
env $(far b) RUST_LOG=${RUST_LOG:-info,p2p_bootstrap=debug} $B/p2p-bootstrap --model "$ID" --layers "$LAYERS" --cuts "$CUTS" \
    --ip 127.0.0.1 --port 4001 --key "$LOG.bootstrap.key" > "$LOG.bootstrap.log" 2>&1 &
boot=$!; pids=()
trap 'kill "${pids[@]}" $boot $hurt $later $sampler 2>/dev/null; kill -CONT "${pids[@]}" 2>/dev/null; wait 2>/dev/null' EXIT
until grep -qs "listening on /ip4/127.0.0.1/udp" "$LOG.bootstrap.log"; do
    kill -0 $boot 2>/dev/null || { echo "bootstrap died: $LOG.bootstrap.log"; exit 1; }
    sleep 0.1
done
BOOT=$(grep -o "/ip4/127.0.0.1/udp/4001/quic-v1/p2p/[A-Za-z0-9]*" "$LOG.bootstrap.log" | head -1)
for ((k = 0; k < n; k++)); do start_node $k; done
[ -n "$READY" ] && for ((k = 0; k < n; k++)); do until grep -qs ") loaded" "$LOG.node$k.log" || ! kill -0 ${pids[$k]}; do sleep 0.2; done; done && sleep 2
if [ -n "$HURT" ]; then
    (read -r sig places after <<< "$HURT"
     until grep -q " path " "$LOG.bootstrap.log"; do sleep 0.1; done; sleep "${after:-2}"
     path=($(sed 's/\x1b\[[0-9;]*m//g' "$LOG.bootstrap.log" | grep " path " | head -1 | grep -o '"[A-Za-z0-9]*"' | tr -d '"'))
     for p in ${places//,/ }; do
         [ "$p" = head ] && p=$((ranges - 1))
         f=$(grep -l "node 12D3Koo[A-Za-z0-9]*${path[$p]}" "$LOG".node*.log); k=${f##*.node}; k=${k%.log}
         echo "$sig to node $k, place $p of the path"; kill -"$sig" "${pids[$k]}"
     done) & hurt=$!
fi
if [ -n "$MEM_OUT" ]; then                     # every node's GPU memory, sampled while the client runs
    while :; do nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits; sleep 0.5; done > "$LOG.smi" 2>/dev/null &
    sampler=$!
fi
if [ -n "$LATER" ]; then                       # more nodes once one is lost; they end with this subshell
    (until grep -q " off: \| gone " "$LOG.bootstrap.log"; do sleep 0.2; done; pids=()
     trap 'kill "${pids[@]}" 2>/dev/null; exit' TERM
     for ((k = n; k < n + LATER; k++)); do start_node $k; done; wait) & later=$!
fi
if [ -n "$PROMPTS" ]; then
    while IFS= read -r line; do
        printf -v prompt '%b' "$line"
        client --prompt "$prompt" "$@" < /dev/null | tee -a "$LOG.client.out"
        e=${PIPESTATUS[0]}; [ $e = 0 ] || break
    done < "$PROMPTS"
else
    client "$@" | tee "$LOG.client.out"
    e=${PIPESTATUS[0]}
fi
if [ -n "$MEM_OUT" ]; then
    for k in "${!pids[@]}"; do
        echo "$(grep -o 'layers \[[0-9]*, [-0-9]*) loaded' "$LOG.node$k.log" | tail -1) \
gpu_peak_mib $(awk -F', ' -v p=${pids[$k]} '$1 == p && $2 > m {m = $2} END {print m}' "$LOG.smi") \
host_rss_mib $(( $(ps -o rss= -p ${pids[$k]}) / 1024 ))"
    done | sort -t'[' -k2 -n >> "$MEM_OUT"
fi
exit $e
