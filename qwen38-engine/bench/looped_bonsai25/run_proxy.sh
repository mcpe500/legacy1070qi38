#!/usr/bin/env bash
# Speed proxy for a looped Bonsai 2.5 core (Looped-Qwen3.8 v3.1 loops layers 24..39). Needs the exp/looped-bonsai25 engine
# (build_loop) with QWEN_LOOP_PROXY. Tokens are NOT valid for passes > 1; only time and VRAM are measured.
# Usage: run_proxy.sh [ctx...]   (default 4096 32768). Output: results/proxy_<ctx>_T<passes>.{json,txt,vram,cmd}
set -u
here="$(cd "$(dirname "$0")" && pwd)"
ENGINE="${ENGINE:-$here/../../build_loop/qwen38-engine}"
MODEL="${MODEL:-$HOME/models/27b-bonsai-2.5/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf}"
out="$here/results"; mkdir -p "$out"
P=$'<|im_start|>user\nWrite a Python class LRUCache with get and put in O(1), with docstrings and a short usage example.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
ctxs=("$@"); [ ${#ctxs[@]} -eq 0 ] && ctxs=(4096 32768)
for ctx in "${ctxs[@]}"; do
  for T in 1 2 3 4; do
    name="proxy_${ctx}_T$T"
    [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && { echo "GPU busy, stop"; exit 3; }
    env_loop=(); [ "$T" -gt 1 ] && env_loop=(QWEN_LOOP_PROXY="24:40:$T")
    if [ "$ctx" -le 4096 ]; then extra=(-p "$P" --parse-special -n 128); else extra=(--depth-bench "$ctx" -n 32); fi
    cmd=(env "${env_loop[@]}" taskset -c 0-3 "$ENGINE" -m "$MODEL" --gpu-layers auto --ctx "$ctx" --temp 0 --seed 42 "${extra[@]}")
    printf '%q ' "${cmd[@]}" > "$out/$name.cmd"; echo >> "$out/$name.cmd"
    ( while :; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; sleep 0.25; done ) > "$out/$name.vram" 2>/dev/null &
    mon=$!
    "${cmd[@]}" > "$out/$name.json" 2> "$out/$name.txt"; rc=$?
    kill $mon 2>/dev/null; wait $mon 2>/dev/null
    tps=$(grep -o '"decode_tok_s":[0-9.]*' "$out/$name.json" | tail -1 | cut -d: -f2)
    echo "$name rc=$rc decode_tok_s=${tps:-NA} peak_vram_mib=$(sort -n "$out/$name.vram" | tail -1)"
  done
done
