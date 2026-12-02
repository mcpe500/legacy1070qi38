#!/usr/bin/env bash
# Interleaved A/B of one switch on the ADAPTIVE MTP path (--mtp-adaptive 1, up to 4 drafts, the engine default config) for 3 prompts:
# ab_mtp_adaptive.sh NAME "ENV_A" "ENV_B" ROUNDS      -> results/<NAME>{A,B}<i>_amtp_<prompt>.json ; summary with ab_summary.py NAME ROUNDS
set -u
here="$(cd "$(dirname "$0")" && pwd)"; eng="$(cd "$here/../.." && pwd)"
n="$1"; ea="$2"; eb="$3"; rounds="${4:-2}"
[ "$ea" = "-" ] && ea=""; [ "$eb" = "-" ] && eb=""
ENGINE="${ENGINE:-$eng/build/qwen38-engine}"; MODEL="${MODEL:-$HOME/models/27b-bonsai-2.5/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf}"
HEAD="${B25HEAD:-$HOME/kiro-tmp/bonsai25/b25_head_blk64.gguf}"; PR="$eng/bench/results/bonsai25_vs_2/prompts"
for i in $(seq 1 "$rounds"); do for side in A B; do
  e="$ea"; [ "$side" = B ] && e="$eb"
  for p in p512_chat coding_chat id_chat; do
    if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || pgrep -x llama-server >/dev/null; then echo "GPU busy"; exit 3; fi
    o="$here/results/${n}${side}${i}_amtp_$p"
    cmd=(env $e taskset -c 0-3 "$ENGINE" -m "$MODEL" --gpu-layers auto --temp 0 --seed 42 --ctx 4096 -f "$PR/$p.txt" --parse-special -n 256 --mtp-gguf "$HEAD" --mtp-adaptive 1 --mtp-steps 2)
    printf '%q ' "${cmd[@]}" > "$o.cmd"; echo >> "$o.cmd"
    "${cmd[@]}" > "$o.json" 2> "$o.txt"
    echo "${n}${side}${i}_amtp_$p rc=$? $(tail -c 1500 "$o.json" | tr '\n' ' ' | grep -o '"decode_tok_s":[0-9.]*' | head -1)"
  done
done; done
python3 "$here/ab_summary.py" "$n" "$rounds"
