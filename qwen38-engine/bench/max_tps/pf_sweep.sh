#!/usr/bin/env bash
# Prefill sweep of one engine switch set on the 4K chat prompt: pf_sweep.sh NAME "ENV" "ARGS" [ROUNDS]   -> results/pf_<NAME>_r<i>.{json,txt,cmd}
# One GPU job at a time; prints prefill_tok_s per round (numbers from the .json files).
set -u
here="$(cd "$(dirname "$0")" && pwd)"; eng="$(cd "$here/../.." && pwd)"
n="$1"; envs="$2"; args="$3"; rounds="${4:-3}"
[ "$envs" = "-" ] && envs=""
ENGINE="${ENGINE:-$eng/build/qwen38-engine}"
MODEL="${MODEL:-$HOME/models/27b-bonsai-2.5/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf}"
PR="$eng/bench/results/bonsai25_vs_2/prompts/p4k_chat.txt"
for i in $(seq 1 "$rounds"); do
  if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || pgrep -x llama-server >/dev/null; then echo "GPU busy"; exit 3; fi
  cmd=(env $envs taskset -c 0-3 "$ENGINE" -m "$MODEL" --gpu-layers auto --temp 0 --seed 42 --ctx 4096 -f "$PR" --parse-special -n 4 $args)
  printf '%q ' "${cmd[@]}" > "$here/results/pf_${n}_r$i.cmd"; echo >> "$here/results/pf_${n}_r$i.cmd"
  "${cmd[@]}" > "$here/results/pf_${n}_r$i.json" 2> "$here/results/pf_${n}_r$i.txt"
  echo "pf_${n}_r$i rc=$? $(tail -c 1500 "$here/results/pf_${n}_r$i.json" | tr '\n' ' ' | grep -o '"prefill_tok_s":[0-9.]*' | head -1) $(grep -o '"t_max":[0-9]*' "$here/results/pf_${n}_r$i.json" | head -1)"
done
