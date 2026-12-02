#!/usr/bin/env bash
# FEAT-004 configuration sweep: 4K decode (LRU prompt, 128 tokens, temp 0 seed 42), no MTP and adaptive MTP, with GPU clock/throttle log.
# Output results/cfg_<name>.{cmd,json,txt,clk}; cfg_table.txt. One GPU job at a time.
set -u
here="$(cd "$(dirname "$0")" && pwd)"; eng="$(cd "$here/../.." && pwd)"; out="$here/results"
E="$eng/build/qwen38-engine"; M="$HOME/models/27b-bonsai-2.5/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf"; H="$HOME/kiro-tmp/bonsai25/b25_head_blk64.gguf"
run() { # name cpus env -- args
  local name="cfg_$1" cpus="$2" envs="$3"; shift 3
  [ -f "$out/$name.rc" ] && return 0
  if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || pgrep -x llama-server >/dev/null; then echo busy; exit 3; fi
  local cmd=(env $envs taskset -c "$cpus" "$E" -m "$M" --gpu-layers auto --ctx 4096 --parse-special --temp 0 --seed 42 -f /tmp/lru_prompt.txt -n 128 "$@")
  printf '%q ' "${cmd[@]}" > "$out/$name.cmd"; echo >> "$out/$name.cmd"
  ( while :; do nvidia-smi --query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu,clocks_throttle_reasons.active --format=csv,noheader; sleep 1; done ) > "$out/$name.clk" 2>/dev/null & local mon=$!
  "${cmd[@]}" > "$out/$name.json" 2> "$out/$name.txt"; echo $? > "$out/$name.rc"; kill $mon 2>/dev/null; wait $mon 2>/dev/null
}
for r in 1 2; do
 run def_r$r 0-3 "" 
 run graph0_r$r 0-3 "" --cuda-graph 0
 run kvf32_r$r 0-3 "" --kv f32
 run thr1_r$r 0-3 "" --threads 1
 run thr2_r$r 0-3 "" --threads 2
 run thr8_r$r 0-7 "" --threads 8
 run cpu0246_r$r 0,2,4,6 ""
 run cpu07_r$r 0-7 ""
 run cpu0_r$r 0 "" 
 run head0_r$r 0-3 "" --gpu-head 0
 run smt0_r$r 0-3 "" --stream-min-t 0
 run pin0_r$r 0-3 "" --pin-stream 0
 run mtp_def_r$r 0-3 "" --mtp-gguf $H
 run mtp_graph0_r$r 0-3 "" --mtp-gguf $H --cuda-graph 0
 run mtp_thr1_r$r 0-3 "" --mtp-gguf $H --threads 1
 run mtp_cpu0246_r$r 0,2,4,6 "" --mtp-gguf $H
done
python3 - "$out" <<'PY' | tee "$out/cfg_table.txt"
import json,sys,glob,os,collections
o=sys.argv[1]; d=collections.defaultdict(list); ids={}
for f in sorted(glob.glob(o+"/cfg_*_r?.json")):
    n=os.path.basename(f)[4:-5]; k=n[:-3]
    try: s=open(f).read(); r=json.loads(s[s.rfind("\n{")+1:])
    except Exception: print(n,"FAILED",open(f[:-5]+".txt").read()[-150:].replace("\n"," ")); continue
    d[k].append(r["decode_tok_s"]); ids.setdefault(k,r["ids"])
    clk=[l.split(",") for l in open(f[:-5]+".clk").read().splitlines() if l.strip()]
d0=sum(d["def"])/len(d["def"]) if d["def"] else 1
for k,v in d.items(): print(f"{k:14s} {' '.join('%.3f'%x for x in v)}  mean {sum(v)/len(v):.3f}  vs def(no-MTP) {sum(v)/len(v)/d0:.3f}  ids==def {ids[k]==ids['def']}")
PY
