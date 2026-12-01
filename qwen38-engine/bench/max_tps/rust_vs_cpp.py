#!/usr/bin/env python3
"""Summarise results/rv_*.json (run_rust.sh) into results/rust_vs_cpp.txt: median tok/s of the repeats and an ids equality check."""
import glob, json, os, re, statistics, sys
here = os.path.dirname(os.path.abspath(__file__)); res = os.path.join(here, "results")
base_ids = open(os.path.join(res, "base_ids_nomtp.txt")).read().strip()
rows = []; ok_all = True
def rd(cfg, impl):
    vals, ids = [], []
    for f in sorted(glob.glob(os.path.join(res, f"rv_{cfg}_{impl}_r*.json"))):
        t = open(f).read()
        m = re.search(r'"decode_tok_s":([0-9.]+)', t); vals.append(float(m.group(1)))
        key = r'"ids":\[[0-9,]*\]' if cfg == "dec4k" else r'"depth_ids":\[[0-9,]*\]'
        ids.append(re.search(key, t).group(0))
    return vals, ids
out = ["config | impl | decode tok/s r1,r2,r3 | median | vs cpp | ids"]
for cfg in ["dec4k", "d32768", "d102400"]:
    cpp_v, cpp_i = rd(cfg, "cpp"); ref = cpp_i[0]
    if cfg == "dec4k" and ref != base_ids: ok_all = False; out.append("WARNING: cpp ids differ from base_ids_nomtp")
    for impl in ["cpp", "rust_scalar", "rust_avx2"]:
        v, i = rd(cfg, impl)
        same = all(x == ref for x in i) and len(i) == len(cpp_i)
        ok_all &= same
        med = statistics.median(v); mc = statistics.median(cpp_v)
        out.append(f"{cfg} | {impl} | {', '.join(f'{x:.4f}' for x in v)} | {med:.4f} | {(med / mc - 1) * 100:+.3f} % | {'identical' if same else 'MISMATCH'} ({len(i)} runs)")
out.append(f"all_ids_identical={ok_all}")
open(os.path.join(res, "rust_vs_cpp.txt"), "w").write("\n".join(out) + "\n")
print("\n".join(out)); sys.exit(0 if ok_all else 1)
