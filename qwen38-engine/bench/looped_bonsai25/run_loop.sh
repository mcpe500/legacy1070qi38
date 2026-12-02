#!/usr/bin/env bash
# Real looped Bonsai 2.5 (Looped-Qwen3.8 adapter) speed/VRAM/MTP measurements. One GPU job at a time, sequential.
# Usage: run_loop.sh speed [ctx...]   decode tok/s + peak VRAM, T=1..3 (default ctx 4096 32768)
#        run_loop.sh prefill          prefill tok/s from a ~3.9K-token ChatML prompt at ctx 4096, T=1..3
#        run_loop.sh prefill32k       prefill tok/s from a ~28K-token prompt at ctx 32768, T=1..3
#        run_loop.sh mtp              Bonsai head, --mtp-steps 2 --mtp-adaptive 0, T=1/2, 3 prompts, vs no-MTP at the same T
# Output: results/loop_<ctx>_T<T>.{json,txt,vram,cmd}, loop_prefill_T<T>.*, loop_mtp_T<T>_<prompt>_{mtp,base}.*
# T=1 is --loop-passes 1 (production path, no adapter). Tokens are real (adapter applied); T>1 uses --loop-adapter v3.1.
set -u
here="$(cd "$(dirname "$0")" && pwd)"
ENGINE="${ENGINE:-$here/../../build/qwen38-engine}"
MODEL="${MODEL:-$HOME/models/27b-bonsai-2.5/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf}"
HEAD="${B25HEAD:-$HOME/kiro-tmp/bonsai25/b25_head_blk64.gguf}"
PR="$here/../results/bonsai25_vs_2/prompts"
out="$here/results"; mkdir -p "$out"
P=$'<|im_start|>user\nWrite a Python class LRUCache with get and put in O(1), with docstrings and a short usage example.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'

run() {  # name, then engine args
  local name="$1"; shift
  if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || pgrep -x llama-server >/dev/null; then echo "GPU busy, stop"; exit 3; fi
  local cmd=(taskset -c 0-3 "$ENGINE" -m "$MODEL" --gpu-layers auto --temp 0 --seed 42 "$@")
  printf '%q ' "${cmd[@]}" > "$out/$name.cmd"; echo >> "$out/$name.cmd"
  ( while :; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; sleep 0.25; done ) > "$out/$name.vram" 2>/dev/null &
  local mon=$!
  "${cmd[@]}" > "$out/$name.json" 2> "$out/$name.txt"; local rc=$?
  kill $mon 2>/dev/null; wait $mon 2>/dev/null
  echo "$name rc=$rc peak_vram_mib=$(sort -n "$out/$name.vram" | tail -1) $(tail -c 700 "$out/$name.json" | tr '\n' ' ' | grep -o '"decode_tok_s":[0-9.]*' | head -1)"
}
loopargs() { local T="$1"; if [ "$T" -gt 1 ]; then echo "--loop-passes $T --loop-adapter v3.1"; else echo "--loop-passes 1"; fi; }

mode="${1:-speed}"; shift || true
case "$mode" in
speed)
  ctxs=("$@"); [ ${#ctxs[@]} -eq 0 ] && ctxs=(4096 32768)
  for ctx in "${ctxs[@]}"; do for T in 1 2 3; do
    if [ "$ctx" -le 4096 ]; then extra=(-p "$P" --parse-special -n 128); else extra=(--depth-bench "$ctx" -n 32); fi
    run "loop_${ctx}_T$T" --ctx "$ctx" $(loopargs $T) "${extra[@]}"
  done; done ;;
prefill)
  for T in 1 2 3; do
    run "loop_prefill_T$T" --ctx 4096 $(loopargs $T) -f "$PR/p4k_chat.txt" --parse-special -n 16
  done ;;
prefill32k)   # ~28K-token prefix of the 102K repro prompt (first 80000 bytes), ctx 32768: prefill tok/s at long context
  src="$(mktemp /tmp/loop_p32k.XXXXXX)"; head -c 80000 "$here/../repro/prompt102k_prefix.txt" > "$src"
  for T in 1 2 3; do
    run "loop_prefill32k_T$T" --ctx 32768 $(loopargs $T) -f "$src" --parse-special -n 16
  done
  rm -f "$src" ;;
mtp)
  for T in 1 2; do for p in p512_chat coding_chat id_chat; do
    run "loop_mtp_T${T}_${p}_base" --ctx 4096 $(loopargs $T) -f "$PR/$p.txt" --parse-special -n 256 --mtp-steps 0
    run "loop_mtp_T${T}_${p}_mtp" --ctx 4096 $(loopargs $T) -f "$PR/$p.txt" --parse-special -n 256 --mtp-gguf "$HEAD" --mtp-adaptive 0 --mtp-steps 2
  done; done
  python3 - "$out" <<'EOF'
import json, sys, os
o = sys.argv[1]
def j(n):
    s = open(os.path.join(o, n + ".json")).read(); return json.loads(s[s.rfind("\n{") + 1:])
for T in (1, 2):
    for p in ("p512_chat", "coding_chat", "id_chat"):
        b = j(f"loop_mtp_T{T}_{p}_base"); m = j(f"loop_mtp_T{T}_{p}_mtp")
        acc = m["draft_n_accepted"] / m["draft_n"] * 100 if m.get("draft_n") else 0
        print(f"T={T} {p}: base {b['decode_tok_s']:.2f} mtp {m['decode_tok_s']:.2f} acc {m['draft_n_accepted']}/{m['draft_n']} ({acc:.1f}%) lossless={m['ids'] == b['ids']} n={m['generated_tokens']}")
EOF
  ;;
esac
