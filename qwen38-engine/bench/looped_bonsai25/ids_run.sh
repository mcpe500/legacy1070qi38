#!/usr/bin/env bash
# Greedy ids of the LRU prompt (128 tokens, ctx 4096, --gpu-layers auto, temp 0, seed 42), written as one JSON id list.
# Usage: ids_run.sh ENGINE OUT.txt [extra engine args...]      e.g.  ids_run.sh build/qwen38-engine ids.txt --mtp-steps 0
# Used for the "default path == build_base" regression gate (cmp of two OUT files).
set -u
ENGINE="$1"; OUT="$2"; shift 2
MODEL="${MODEL:-$HOME/models/27b-bonsai-2.5/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf}"
PROMPT="${PROMPT:-/tmp/lru_prompt.txt}"
[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && { echo "GPU busy, stop"; exit 3; }
pgrep -x llama-server >/dev/null && { echo "llama-server running, stop"; exit 3; }
tmp="$(mktemp)"
taskset -c 0-3 "$ENGINE" -m "$MODEL" --gpu-layers auto --ctx 4096 --temp 0 --seed 42 -f "$PROMPT" --parse-special -n 128 "$@" > "$tmp" 2> "/tmp/$(basename "$OUT").err"
rc=$?
grep -o '"ids":\[[0-9,]*\]' "$tmp" > "$OUT"
rm -f "$tmp"
echo "rc=$rc ids=$(grep -o ',' "$OUT" | wc -l)+1 -> $OUT"
exit $rc
