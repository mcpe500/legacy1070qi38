#!/usr/bin/env bash
# FEAT-004 MTP sweep: 3 prompts x configs, ctx 4096, 256 tokens, temp 0 seed 42. One GPU job at a time.
# Usage: mtp_sweep.sh TAG   -> results/TAG_<cfg>_<prompt>.{cmd,json,txt}, TAG_table.txt (tok/s, acceptance, lossless vs base ids)
set -u
here="$(cd "$(dirname "$0")" && pwd)"; eng="$(cd "$here/../.." && pwd)"
TAG="${1:?tag}"; ENGINE="${ENGINE:-$eng/build/qwen38-engine}"
MODEL="$HOME/models/27b-bonsai-2.5/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf"
H="$HOME/kiro-tmp/bonsai25/b25_head_blk64.gguf"; W="$HOME/models/looped-qwen38"
PR="$eng/bench/results/bonsai25_vs_2/prompts"; out="$here/results"; mkdir -p "$out"
run() { # name prompt env -- args
  local name="${TAG}_$1_$2"; local pr="$2"; local envs="$3"; shift 3
  [ -f "$out/$name.rc" ] && return 0
  if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || pgrep -x llama-server >/dev/null; then echo "GPU busy"; exit 3; fi
  local cmd=(env $envs taskset -c 0-3 "$ENGINE" -m "$MODEL" --gpu-layers auto --ctx 4096 --parse-special -n 256 --temp 0 --seed 42 -f "$PR/$pr.txt" "$@")
  printf '%q ' "${cmd[@]}" > "$out/$name.cmd"; echo >> "$out/$name.cmd"
  "${cmd[@]}" > "$out/$name.json" 2> "$out/$name.txt"; echo $? > "$out/$name.rc"
}
cfgs() { # lines: name|env|args
cat <<C
base||--mtp-steps 0
s1||--mtp-gguf $H --mtp-adaptive 0 --mtp-steps 1
s2||--mtp-gguf $H --mtp-adaptive 0 --mtp-steps 2
s3||--mtp-gguf $H --mtp-adaptive 0 --mtp-steps 3
ad||--mtp-gguf $H --mtp-adaptive 1
ad_k3_c70||--mtp-gguf $H --mtp-adaptive 1 --mtp-p-keep 0.3 --mtp-p-cont 0.7
ad_k3_c85||--mtp-gguf $H --mtp-adaptive 1 --mtp-p-keep 0.3 --mtp-p-cont 0.85
ad_k3_c95||--mtp-gguf $H --mtp-adaptive 1 --mtp-p-keep 0.3 --mtp-p-cont 0.95
ad_k5_c70||--mtp-gguf $H --mtp-adaptive 1 --mtp-p-keep 0.5 --mtp-p-cont 0.7
ad_k5_c95||--mtp-gguf $H --mtp-adaptive 1 --mtp-p-keep 0.5 --mtp-p-cont 0.95
ad_k7_c70||--mtp-gguf $H --mtp-adaptive 1 --mtp-p-keep 0.7 --mtp-p-cont 0.7
ad_k7_c85||--mtp-gguf $H --mtp-adaptive 1 --mtp-p-keep 0.7 --mtp-p-cont 0.85
ad_k7_c95||--mtp-gguf $H --mtp-adaptive 1 --mtp-p-keep 0.7 --mtp-p-cont 0.95
ad_k0_c85||--mtp-gguf $H --mtp-adaptive 1 --mtp-p-keep 0.0 --mtp-p-cont 0.85
ad_w64||--mtp-gguf $H --mtp-adaptive 1 --mtp-window 64
ad_w256||--mtp-gguf $H --mtp-adaptive 1 --mtp-window 256
s2_vt3||--mtp-gguf $H --mtp-adaptive 0 --mtp-steps 2 --verify-t 3
s2_vt5||--mtp-gguf $H --mtp-adaptive 0 --mtp-steps 2 --verify-t 5
ad_vt5||--mtp-gguf $H --mtp-adaptive 1 --verify-t 5
ad_pld||--mtp-gguf $H --mtp-adaptive 1 --pld 1
s2_pld||--mtp-gguf $H --mtp-adaptive 0 --mtp-steps 2 --pld 1
s2_sparse|QWEN_MTP_SPARSE=1|--mtp-gguf $H --mtp-adaptive 0 --mtp-steps 2
ad_sparse|QWEN_MTP_SPARSE=1|--mtp-gguf $H --mtp-adaptive 1
s2_lq4||--mtp-gguf $W/looped_mtp_blk64_q4_k_m.gguf --mtp-adaptive 0 --mtp-steps 2
s2_lq8||--mtp-gguf $W/looped_mtp_blk64_q8_0.gguf --mtp-adaptive 0 --mtp-steps 2
C
}
for p in p512_chat coding_chat id_chat; do
  while IFS='|' read -r n e a; do run "$n" "$p" "$e" $a; done < <(cfgs)
done
python3 - "$out" "$TAG" <<'PY' | tee "$out/${TAG}_table.txt"
import json,sys,os,glob
o,t=sys.argv[1:3]
def j(n):
    try: s=open(f"{o}/{n}.json").read(); return json.loads(s[s.rfind("\n{")+1:])
    except Exception: return None
names=[]
for f in sorted(glob.glob(f"{o}/{t}_*_p512_chat.cmd")): names.append(os.path.basename(f)[len(t)+1:-len("_p512_chat.cmd")])
for p in ("p512_chat","coding_chat","id_chat"):
    b=j(f"{t}_base_{p}")
    print(f"== {p}: base {b['decode_tok_s']:.2f}" if b else f"== {p}: no base")
    rows=[]
    for n in names:
        r=j(f"{t}_{n}_{p}")
        if not r or not b: print(f"  {n}: no result"); continue
        acc=100*r["draft_n_accepted"]/r["draft_n"] if r.get("draft_n") else 0
        rows.append((r["decode_tok_s"],n,acc,r["ids"]==b["ids"],r["cycles"]))
    for s,n,acc,l,c in sorted(rows,reverse=True): print(f"  {n:12s} {s:7.2f} tok/s ({s/b['decode_tok_s']:.3f}x) acc {acc:5.1f}% cycles {c} lossless={l}")
PY
