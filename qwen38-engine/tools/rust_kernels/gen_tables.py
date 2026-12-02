#!/usr/bin/env python3
"""Regenerates src/tables.rs (iso3 codebook + group quaternions) from src/common/tables.inc."""
import re, os
here = os.path.dirname(os.path.abspath(__file__))
t = open(os.path.join(here, "../../src/common/tables.inc")).read()
out = "//! GENERATED from src/common/tables.inc by tools/rust_kernels/gen_tables.py (iso3 codebook and group quaternions). Do not edit.\n"
for name in ("iso3_codebook", "iso3_quat_w", "iso3_quat_x", "iso3_quat_y", "iso3_quat_z"):
    m = re.search(r"QT_BEGIN\(float, %s, (\d+)\)(.*?)QT_END\(\)" % name, t, re.S)
    vals = [v.strip().rstrip("f") + "_f32" for v in m.group(2).replace("\n", " ").split(",") if v.strip()]
    assert len(vals) == int(m.group(1))
    out += "pub static %s: [f32; %s] = [%s];\n" % (name.upper(), m.group(1), ", ".join(vals))
open(os.path.join(here, "src/tables.rs"), "w").write(out)
