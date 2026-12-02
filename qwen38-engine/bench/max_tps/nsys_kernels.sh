#!/usr/bin/env bash
# nsys kernel table per decode token. Usage: nsys_kernels.sh NAME ENGINE args...   (env passes through). Output: /tmp/nsys/NAME.sqlite
set -u
n=$1; E=$2; shift 2
{ [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && ! pgrep -x llama-server >/dev/null; } || { echo busy; exit 3; }
/usr/local/cuda-12.6/bin/nsys profile --trace=cuda,nvtx,osrt --cuda-graph-trace=node --force-overwrite=true --export=sqlite -o /tmp/nsys/$n taskset -c 0-3 $E -m $HOME/models/27b-bonsai-2.5/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf --gpu-layers auto --temp 0 --seed 42 "$@" > /tmp/nsys/$n.json 2> /tmp/nsys/$n.err
echo rc=$?
