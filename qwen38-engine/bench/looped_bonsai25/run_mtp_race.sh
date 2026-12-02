#!/usr/bin/env bash
# MTP race on Bonsai 2.5 PTQ1_0 (no loop, T=1): does the Looped-Qwen3.8 "calibrated BF16 MTP" head help our engine today?
# Same ChatML prompts and settings as the #69 race (ctx 4096, 256 tokens, temp 0, seed 42, --mtp-adaptive 0 --mtp-steps 2).
# Lossless = same ids as the --mtp-steps 0 run of the same prompt. Output: results/race_<cfg>_<prompt>.{json,txt,cmd}
set -u
here="$(cd "$(dirname "$0")" && pwd)"
ENGINE="${ENGINE:-$here/../../build/qwen38-engine}"
MODEL="${MODEL:-$HOME/models/27b-bonsai-2.5/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf}"
PR="$here/../results/bonsai25_vs_2/prompts"
W="$HOME/models/looped-qwen38"
declare -A heads=(
  [looped_q4km]="$W/looped_mtp_blk64_q4_k_m.gguf"
  [looped_q8]="$W/looped_mtp_blk64_q8_0.gguf"
  [b25head]="${B25HEAD:-$HOME/kiro-tmp/bonsai25/b25_head_blk64.gguf}"
  [r3_q4km]="$HOME/models/27b-bonsai/procreations-mtp/r3_mtp_blk64_q4_k_m.gguf"
)
out="$here/results"; mkdir -p "$out"
run() {
  local name="$1"; shift
  [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && { echo "GPU busy, stop"; exit 3; }
  local cmd=(taskset -c 0-3 "$ENGINE" -m "$MODEL" --gpu-layers auto --ctx 4096 --parse-special -n 256 --temp 0 --seed 42 "$@")
  printf '%q ' "${cmd[@]}" > "$out/$name.cmd"; echo >> "$out/$name.cmd"
  "${cmd[@]}" > "$out/$name.json" 2> "$out/$name.txt"
}
for p in p512_chat coding_chat id_chat; do
  run "race_base_$p" -f "$PR/$p.txt" --mtp-steps 0
  for h in looped_q4km looped_q8 b25head r3_q4km; do
    [ -f "${heads[$h]}" ] || { echo "missing ${heads[$h]}"; continue; }
    run "race_${h}_$p" -f "$PR/$p.txt" --mtp-gguf "${heads[$h]}" --mtp-adaptive 0 --mtp-steps 2
  done
done
python3 - "$out" <<'EOF'
import json, sys, os
o = sys.argv[1]
def j(n):
    s = open(os.path.join(o, n + ".json")).read(); return json.loads(s[s.rfind("\n{") + 1:])
for p in ("p512_chat", "coding_chat", "id_chat"):
    b = j(f"race_base_{p}")
    print(f"{p}: base {b['decode_tok_s']:.2f} tok/s [{b['generated_tokens']}]")
    for h in ("looped_q4km", "looped_q8", "b25head", "r3_q4km"):
        try: r = j(f"race_{h}_{p}")
        except Exception as e: print(f"  {h}: no result ({e})"); continue
        acc = r["draft_n_accepted"] / r["draft_n"] * 100 if r.get("draft_n") else 0
        print(f"  {h}: {r['decode_tok_s']:.2f} tok/s ({acc:.1f} %) [{r['generated_tokens']}] lossless={r['ids'] == b['ids']}")
EOF
