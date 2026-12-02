#!/usr/bin/env python3
"""Median decode/prefill tok/s per config of an interleaved ab.sh run: ab_summary.py NAME ROUNDS (reads results/<NAME>{A,B}<i>_*.json)."""
import glob, json, os, re, statistics as S, sys
res = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
name, rounds = sys.argv[1], int(sys.argv[2])
def val(path, key):
    t = open(path).read()
    m = re.findall(r'"%s":([0-9.]+)' % key, t)
    return float(m[-1]) if m else None
cfgs = {}
for side in "AB":
    for i in range(1, rounds + 1):
        for f in sorted(glob.glob(f"{res}/{name}{side}{i}_*.json")):
            cfg = os.path.basename(f)[len(f"{name}{side}{i}_"):-5]
            v = val(f, "decode_tok_s"); p = val(f, "prefill_tok_s")
            cfgs.setdefault(cfg, {}).setdefault(side, []).append((v, p))
for cfg, d in sorted(cfgs.items()):
    out = [cfg]
    for key, idx in (("decode", 0), ("prefill", 1)):
        a = [x[idx] for x in d.get("A", []) if x[idx]]; b = [x[idx] for x in d.get("B", []) if x[idx]]
        if a and b:
            ma, mb = S.median(a), S.median(b)
            out.append(f"{key}: A {ma:.4f} ({', '.join('%.3f' % x for x in a)}) B {mb:.4f} ({', '.join('%.3f' % x for x in b)}) B/A {100 * (mb / ma - 1):+.2f}%")
    print(" | ".join(out))
