#!/usr/bin/env bash
# Interleaved prefill of the 32K-depth prompt (80000-byte prefix, ctx 32768) on two engines: pf32.sh NAME ROUNDS ; A = build_base (bd1a69b), B = build.
# results/<NAME>{A,B}<i>_prefill32k.{json,txt,cmd}; prints prefill_tok_s per run.
set -u
here="$(cd "$(dirname "$0")" && pwd)"; eng="$(cd "$here/../.." && pwd)"
n="$1"; rounds="${2:-2}"
MODEL="$HOME/models/27b-bonsai-2.5/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf"
src="$(mktemp /tmp/mt_p32k.XXXXXX)"; head -c 80000 "$eng/bench/repro/prompt102k_prefix.txt" > "$src"
for i in $(seq 1 "$rounds"); do for side in A B; do
  e="$eng/build/qwen38-engine"; [ "$side" = A ] && e="$eng/build_base/qwen38-engine"
  if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || pgrep -x llama-server >/dev/null; then echo busy; exit 3; fi
  o="$here/results/${n}${side}${i}_prefill32k"
  taskset -c 0-3 "$e" -m "$MODEL" --gpu-layers auto --temp 0 --seed 42 --ctx 32768 -f "$src" --parse-special -n 16 > "$o.json" 2> "$o.txt"
  echo "${n}${side}${i} rc=$? $(tail -c 1500 "$o.json" | tr '\n' ' ' | grep -o '"prefill_tok_s":[0-9.]*' | head -1)"
done; done; rm -f "$src"
