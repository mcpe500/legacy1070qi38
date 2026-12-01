#!/usr/bin/env python3
"""rustc's LLVM cannot target sm_61, so PTX is emitted for sm_70 and patched: .target sm_61; the dynamic shared symbol rk_smem
(no rustc way to declare extern shared); per-kernel .maxntid / .minnctapersm from the table below (launch bounds)."""
import re, sys
src, dst = sys.argv[1], sys.argv[2]
t = open(src).read()
t = re.sub(r"\.version \d+\.\d+", ".version 8.5", t, 1)
t = t.replace(".target sm_70", ".target sm_61")
t = t.replace(".address_size 64", ".address_size 64\n\n.extern .shared .align 16 .b8 rk_smem[];", 1)
BOUNDS = {}   # name -> (maxntid, minnctapersm) ; filled from kernels.txt
try:
    for ln in open(__file__.replace("patch_ptx.py", "bounds.txt")):
        ln = ln.split("#")[0].split()
        if len(ln) >= 2: BOUNDS[ln[0]] = (int(ln[1]), int(ln[2]) if len(ln) > 2 else 0)
except FileNotFoundError: pass
def add(m):
    name = m.group(1)
    for k, (nt, mn) in BOUNDS.items():
        if name.startswith(k):
            return m.group(0) + "\n.maxntid %d, 1, 1" % nt + ("\n.minnctapersm %d" % mn if mn else "")
    return m.group(0)
t = re.sub(r"\.visible \.entry (\w+)\([^)]*\)", add, t, flags=re.S)
open(dst, "w").write(t)
