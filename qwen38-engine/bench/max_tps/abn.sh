#!/usr/bin/env bash
# Interleaved N-way A/B/C...: abn.sh NAME ROUNDS MODE "ENV_0" "ENV_1" ...   ("-" = no extra env). Tags NAME<k>r<i>; prints per-config medians vs config 0.
set -u
here="$(cd "$(dirname "$0")" && pwd)"
n="$1"; rounds="$2"; mode="$3"; shift 3
for i in $(seq 1 "$rounds"); do
  k=0
  for e in "$@"; do
    [ "$e" = "-" ] && e=""
    EXTRA_ENV="$e" REPEATS=1 "$here/run.sh" "${n}${k}r$i" "$mode" || exit $?
    k=$((k+1))
  done
done
python3 - "$here/results" "$n" "$rounds" "$#" <<'PY'
import glob, os, re, statistics as S, sys
res, name, rounds, nc = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
def val(path, key):
    m = re.findall(r'"%s":([0-9.]+)' % key, open(path).read()); return float(m[-1]) if m else None
cfgs = {}
for k in range(nc):
    for i in range(1, rounds + 1):
        for f in sorted(glob.glob(f"{res}/{name}{k}r{i}_*.json")):
            cfg = os.path.basename(f)[len(f"{name}{k}r{i}_"):-5]
            cfgs.setdefault(cfg, {}).setdefault(k, []).append((val(f, "decode_tok_s"), val(f, "prefill_tok_s")))
for cfg, d in sorted(cfgs.items()):
    for key, idx in (("decode", 0), ("prefill", 1)):
        base = [x[idx] for x in d.get(0, []) if x[idx]]
        if not base: continue
        out = [f"{cfg} {key}:"]
        for k in range(nc):
            v = [x[idx] for x in d.get(k, []) if x[idx]]
            if v: out.append(f"[{k}] {S.median(v):.4f} ({', '.join('%.3f' % x for x in v)}) {100 * (S.median(v) / S.median(base) - 1):+.2f}%")
        print(" | ".join(out))
PY
