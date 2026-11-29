#!/usr/bin/env python3
"""Area E (E45): how many PTQ1_0 weights are 0 and how many 128-weight groups are all zero / ultra-sparse.

Reads the GGUF header with bench/gguf_probe.py's reader, memory-maps the tensor data and decodes every PTQ1_0 group
(28 bytes = 26 payload bytes of base-3 digits + fp16 scale, layout in src/common/ternary_spec.hpp) with two 256-entry
tables: zeros5[b] = number of 0-valued weights (digit 1) among the 5 digits of payload byte b (bytes 0..23), zeros4[b]
for the two 4-digit tail bytes (code word = 3 * c4). The byte -> code substitution is kPtq1Code (copied below from
src/common/ternary_spec.hpp). A group with scale d == 0 is all zero too. CPU only (run with CUDA_VISIBLE_DEVICES="").

Usage: CUDA_VISIBLE_DEVICES="" python3 bench/ptq1_zero_scan.py MODEL.gguf [--max-groups-per-tensor N]
"""
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import gguf_probe as gp  # noqa: E402

K_PTQ1_CODE = [
    0, 255, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 255, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29,
    30, 31, 32, 33, 34, 35, 36, 37, 255, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 255, 57, 58, 59,
    60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 255, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90,
    91, 92, 93, 255, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 255, 113, 114, 115, 116, 117, 118, 119, 120,
    121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 255, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 255, 150,
    151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 255, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181,
    182, 183, 184, 185, 186, 255, 187, 188, 189, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 255, 206, 207, 208, 209, 210, 211,
    212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223, 224, 255, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239, 240, 241, 242,
]


def tables():
    z5 = np.zeros(256, np.int32)
    z4 = np.zeros(256, np.int32)
    bad = np.zeros(256, bool)
    for b in range(256):
        c = K_PTQ1_CODE[b]
        if c > 242:
            bad[b] = True
            continue
        v = c
        for _ in range(5):
            z5[b] += (v % 3) == 1
            v //= 3
        if c % 3 == 0:
            v = c // 3
            for _ in range(4):
                z4[b] += (v % 3) == 1
                v //= 3
    return z5, z4, bad


def read_header(path):
    with open(path, "rb") as fh:
        r = gp._R(fh)
        assert r.read(4) == b"GGUF"
        ver = r.unpack("<I")
        n_t = r.unpack("<Q")
        n_kv = r.unpack("<Q")
        align = 32
        for _ in range(n_kv):
            key = r.string(ver).decode("utf-8", "replace")
            vt = r.unpack("<I")
            v = r.value(vt, ver)
            if key == "general.alignment":
                align = int(v)
        tens = []
        for _ in range(n_t):
            name = r.string(ver).decode("utf-8", "replace")
            nd = r.unpack("<I")
            dims = [r.unpack("<Q") for _ in range(nd)]
            tid = r.unpack("<I")
            off = r.unpack("<Q")
            tens.append((name, tid, dims, off))
        base = (fh.tell() + align - 1) // align * align
    return tens, base


def main():
    path = sys.argv[1]
    cap = int(sys.argv[sys.argv.index("--max-groups-per-tensor") + 1]) if "--max-groups-per-tensor" in sys.argv else 0
    tens, base = read_header(path)
    z5, z4, bad = tables()
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    offs = sorted(t[3] for t in tens) + [mm.size - base]
    nxt = {o: offs[i + 1] for i, o in enumerate(offs[:-1])}
    hist = np.zeros(129, np.int64)        # groups by number of zero weights
    by_kind = {}
    tot_w = tot_z = tot_g = d0 = badb = 0
    for name, tid, dims, off in tens:
        if tid != 143:
            continue
        n = int(np.prod(dims))
        g = n // 128
        size = nxt[off] - off
        gb = size // g
        assert gb == 28, (name, size, g)
        a = mm[base + off: base + off + g * 28].reshape(g, 28)
        if cap and g > cap:
            a = a[np.linspace(0, g - 1, cap).astype(np.int64)]
            g = cap
        zc = z5[a[:, :24]].sum(1) + z4[a[:, 24:26]].sum(1)
        dz = (a[:, 26] == 0) & ((a[:, 27] & 0x7F) == 0)
        zc = np.where(dz, 128, zc)
        d0 += int(dz.sum())
        badb += int(bad[a[:, :26]].sum())
        hist += np.bincount(zc, minlength=129)
        tot_w += g * 128
        tot_z += int(zc.sum())
        tot_g += g
        kind = name.split(".", 2)[-1].replace(".weight", "") if name.startswith("blk.") else name
        k = by_kind.setdefault(kind, [0, 0, 0, 0])
        k[0] += g * 128; k[1] += int(zc.sum()); k[2] += int((zc == 128).sum()); k[3] += int((zc >= 96).sum())
    print("file %s  data base %d  PTQ1_0 groups scanned %d (%s)" % (os.path.basename(path), base, tot_g, "sampled" if cap else "all"))
    print("weights %d, zero weights %d = %.3f %%, invalid payload bytes %d, groups with scale 0: %d" % (tot_w, tot_z, 100.0 * tot_z / tot_w, badb, d0))
    for thr in (128, 120, 112, 96, 80, 64):
        c = int(hist[thr:].sum())
        print("groups with >= %3d of 128 weights zero: %10d = %.5f %%" % (thr, c, 100.0 * c / tot_g))
    q = np.cumsum(hist) / tot_g
    print("zeros per group: p5 %d, p50 %d, p95 %d, p99.9 %d, max %d" % tuple(int(np.searchsorted(q, x)) for x in (0.05, 0.5, 0.95, 0.999, 0.999999)))
    nz = np.nonzero(hist)[0]
    print("histogram (zeros per group: groups): " + ", ".join("%d: %d" % (int(i), int(hist[i])) for i in nz))
    print("%-22s %8s %10s %12s" % ("tensor kind", "zero %", "all-0 grp", ">=96 zero grp"))
    for k, v in sorted(by_kind.items()):
        print("%-22s %8.3f %10d %12d" % (k, 100.0 * v[1] / v[0], v[2], v[3]))


if __name__ == "__main__":
    main()
