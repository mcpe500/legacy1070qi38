#!/usr/bin/env bash
# max-tps harness: decode / prefill / MTP / int8-attention / looped measurements with peak VRAM, one GPU job at a time.
# Usage: run.sh TAG [mode...]     TAG = base (build_base, bd1a69b) | new (build) | any name with ENGINE=/path/to/qwen38-engine
#        modes: noise (3x decode 4K), depth (32768 and 102400, -n 32), prefill (4K and 32K), mtp (3 prompts, MTP vs no MTP),
#               qres (QWEN_ATTN_I8=1 at 32768 and 102400), looped (T=2 at 4K), all (default; same order as listed)
# Output: results/<TAG>_<config>.{cmd,json,txt,vram,rc} and results/<TAG>_summary.txt (one line per run, peak VRAM in MiB).
# Env: ENGINE, MODEL, B25HEAD, EXTRA_ENV="A=1 B=2" (extra environment for every run), EXTRA_ARGS (extra engine args), REPEATS (noise, 3).
# Numbers are read from the .json result files, never from the console.
set -u
here="$(cd "$(dirname "$0")" && pwd)"
eng="$(cd "$here/../.." && pwd)"
TAG="${1:?usage: run.sh TAG [mode...]}"; shift || true
case "$TAG" in
  base) ENGINE="${ENGINE:-$eng/build_base/qwen38-engine}" ;;
  *)    ENGINE="${ENGINE:-$eng/build/qwen38-engine}" ;;
esac
MODEL="${MODEL:-$HOME/models/27b-bonsai-2.5/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf}"
HEAD="${B25HEAD:-$HOME/kiro-tmp/bonsai25/b25_head_blk64.gguf}"
PR="$eng/bench/results/bonsai25_vs_2/prompts"
out="$here/results"; mkdir -p "$out"
P=$'<|im_start|>user\nWrite a Python class LRUCache with get and put in O(1), with docstrings and a short usage example.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
[ -s /tmp/lru_prompt.txt ] || printf '%s' "$P" > /tmp/lru_prompt.txt
[ -x "$ENGINE" ] || { echo "engine missing: $ENGINE"; exit 2; }
REPEATS="${REPEATS:-3}"
fail=0

run() {  # run NAME engine-args...   (extra env: EXTRA_ENV plus RUN_ENV set by the caller)
  local name="${TAG}_$1"; shift
  if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || pgrep -x llama-server >/dev/null; then echo "GPU busy, stop"; exit 3; fi
  local cmd=(env ${EXTRA_ENV:-} ${RUN_ENV:-} taskset -c 0-3 "$ENGINE" -m "$MODEL" --gpu-layers auto --temp 0 --seed 42 "$@" ${EXTRA_ARGS:-})
  printf '%q ' "${cmd[@]}" > "$out/$name.cmd"; echo >> "$out/$name.cmd"
  ( while :; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; sleep 0.25; done ) > "$out/$name.vram" 2>/dev/null &
  local mon=$!
  "${cmd[@]}" > "$out/$name.json" 2> "$out/$name.txt"; local rc=$?
  kill $mon 2>/dev/null; wait $mon 2>/dev/null
  echo "$rc" > "$out/$name.rc"; [ "$rc" -eq 0 ] || fail=1
  local line="$name rc=$rc peak_vram_mib=$(sort -n "$out/$name.vram" | tail -1) $(tail -c 1500 "$out/$name.json" | tr '\n' ' ' | grep -o '"decode_tok_s":[0-9.]*' | head -1) $(tail -c 1500 "$out/$name.json" | tr '\n' ' ' | grep -o '"prefill_tok_s":[0-9.]*' | head -1)"
  echo "$line" | tee -a "$out/${TAG}_summary.txt"
}

noise() { for r in $(seq 1 "$REPEATS"); do run "dec4k_r$r" --ctx 4096 -p "$P" --parse-special -n 128; done; }
depth() { for c in 32768 102400; do run "depth${c}" --ctx "$c" --depth-bench "$c" -n 32; done; }
prefill() {
  run prefill4k --ctx 4096 -f "$PR/p4k_chat.txt" --parse-special -n 16
  local src; src="$(mktemp /tmp/mt_p32k.XXXXXX)"; head -c 80000 "$eng/bench/repro/prompt102k_prefix.txt" > "$src"
  run prefill32k --ctx 32768 -f "$src" --parse-special -n 16; rm -f "$src"
}
mtp() { for p in p512_chat coding_chat id_chat; do
  run "mtp_${p}_base" --ctx 4096 -f "$PR/$p.txt" --parse-special -n 256 --mtp-steps 0
  run "mtp_${p}_mtp" --ctx 4096 -f "$PR/$p.txt" --parse-special -n 256 --mtp-gguf "$HEAD" --mtp-adaptive 0 --mtp-steps 2
done; }
qres() { for c in 32768 102400; do RUN_ENV="QWEN_ATTN_I8=1" run "qres_depth${c}" --ctx "$c" --depth-bench "$c" -n 32; done; }
looped() { run looped_T2_4k --ctx 4096 --loop-passes 2 --loop-adapter v3.1 -p "$P" --parse-special -n 128; }

modes=("$@"); [ ${#modes[@]} -eq 0 ] && modes=(all)
for m in "${modes[@]}"; do
  case "$m" in
    noise) noise ;; depth) depth ;; prefill) prefill ;; mtp) mtp ;; qres) qres ;; looped) looped ;;
    all) noise; depth; prefill; mtp; qres; looped ;;
    *) echo "unknown mode $m"; exit 2 ;;
  esac
done
exit $fail
