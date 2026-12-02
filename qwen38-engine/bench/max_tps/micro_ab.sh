#!/usr/bin/env bash
# Interleaved gemv_micro A/B: micro_ab.sh OUT ROUNDS T "ENV_A" "ENV_B" ...   -> OUT (one block per config per round), then a median table
set -u
out="$1"; rounds="$2"; T="$3"; shift 3
{ [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && ! pgrep -x llama-server >/dev/null; } || { echo busy; exit 3; }
: > "$out"
for i in $(seq 1 "$rounds"); do for e in "$@"; do
  echo "== [$e] round $i" >> "$out"; env $e taskset -c 0-3 "$(dirname "$0")/../../build/gemv_micro" "$T" 40 2>&1 | tail -16 >> "$out"; done; done
python3 - "$out" <<'PY'
import re,sys,statistics as S
blocks=re.split(r'^== ',open(sys.argv[1]).read(),flags=re.M)[1:]
d={};order=[]
for b in blocks:
    cfg=re.match(r'\[(.*?)\]',b).group(1)
    if cfg not in order: order.append(cfg)
    for m in re.finditer(r'^(.+?)\s+T=\d\s+([\d.]+) us',b,re.M): d.setdefault(m.group(1).strip(),{}).setdefault(cfg,[]).append(float(m.group(2)))
    m=re.search(r'EMULATED_TOKEN T=\d median ([\d.]+) ms',b)
    if m: d.setdefault('EMULATED_TOKEN ms',{}).setdefault(cfg,[]).append(float(m.group(1)))
print(f"{'':32s}"+"".join(f"{c[:22]:>24s}" for c in order))
for k,v in d.items():
    base=S.median(v[order[0]])
    print(f"{k:32s}"+"".join(f"{S.median(v[c]):10.3f} ({100*(S.median(v[c])/base-1):+5.2f}%)  " for c in order))
PY
