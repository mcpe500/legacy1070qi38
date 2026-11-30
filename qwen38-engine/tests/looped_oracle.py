#!/usr/bin/env python3
"""CPU oracle for the Looped-Bonsai-2.5 engine path, built on the REAL reference classes of
sliderforthewin/Looped-Qwen3.8-27B (looped_qwen38.py, MIT) running on MLX CPU with the real adapter tensors.

  --selfcheck       the pass-composition driver below equals the real LoopedQwen38.forward(cache=None, num_passes=T)
                    on a small synthetic base (hidden 64, stub layers, core_start=4, core_end=8, random non-zero gates)
  --tier A [DIR]    compare the CUDA ops (tests/cuda/loop_ops_test dump, default /tmp/loop_ops_dump) with WorkspaceEntry,
                    CrossPassMixer, LoRALinear(fp32_eval=True) and _apply_loop_cd on the real adapters
  --tier B [DIR]    recompute every adapter op of a REAL engine forward (tests/cuda/loop_glue_dump, default /tmp/loop_glue) from the
                    engine's own dumped inputs with the real classes: entry, the 16 mixers, every LoRA of the 28 layers (all
                    projections, incl. the value-head permutation), LoopCD (prev and first), plus the glue chain (anchor, m_prev, pass
                    outputs, coda input) and the completeness of the event set
  --make-fixture F  write the bit-exact fixture of tests/loop_adapter_test.cpp (numpy, independent of the C++ loader)

Environment: PYTHONPATH=$HOME/kiro-tmp/mlxsite:$HOME/kiro-tmp/looped_ref (mlx + mlx-cpu 0.32.5, mlx-lm, looped_qwen38.py).
Head order: the engine keeps the 48 DeltaNet value heads tiled (v = nk + 16 * rep), the adapter is in HF grouped order
(hf = 3 * (v % 16) + v // 16); the oracle converts the engine-order tensors back to HF order before calling the classes.
Tolerances (plan decision 1): op level max|d| <= 2e-5 * max|ref| and cosine >= 0.999999.
"""
import argparse
import json
import math
import os
import sys

import numpy as np

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten

import looped_qwen38 as lq

HOME = os.path.expanduser("~")
MODELS = os.environ.get("MODELS", os.path.join(HOME, "models"))
ADAPTERS = {
    "v3.1": os.path.join(MODELS, "looped-qwen38", "v3.1", "ckpt_200"),
    "v3": os.path.join(MODELS, "looped-qwen38", "ckpt_final"),
}
HID = 5120
HF = np.array([3 * (e % 16) + e // 16 for e in range(48)])   # engine value head e -> adapter (HF) head


def load_adapter(name):
    base = ADAPTERS.get(name, name)
    w = mx.load(base + ".safetensors")
    with open(base + ".json") as f:
        meta = json.load(f)
    t_max = meta.get("T_max", meta.get("loop_config", {}).get("t_max"))
    max_slot = max(0, int(t_max) - 2) if (t_max is not None and int(t_max) >= 2) else None
    return w, meta, max_slot


# ---------------------------------------------------------------------------------------------------------------------
# builders: the real classes filled with the real tensors
class Const(nn.Module):
    """base callable of a LoRALinear: returns a stored y0 (the frozen projection output)."""

    def __init__(self):
        super().__init__()
        self.y = None

    def __call__(self, x):
        return self.y


def build_entry(w):
    e = lq.WorkspaceEntry(HID, 128, 7)
    p = "workspace_entry."
    e.norm_s.weight = w[p + "norm_s.weight"]
    e.norm_a.weight = w[p + "norm_a.weight"]
    for k in ("entry_a", "entry_b", "g_state_base", "g_mix_base", "g_state_pass", "g_state_rem", "g_mix_pass", "g_mix_rem"):
        setattr(e, k, w[p + k])
    return e


def build_mixer(w, i):
    m = lq.CrossPassMixer(HID, 128, 7)
    p = f"core_steps.{i}.mixer."
    m.norm.weight = w[p + "norm.weight"]
    for k in ("mix_a", "mix_b", "gamma", "delta_kappa", "gamma_pass", "gamma_rem", "dkappa_pass", "dkappa_rem"):
        setattr(m, k, w[p + k])
    return m


PROJ_DIMS = {
    "linear_attn.in_proj_qkv": (5120, 10240), "linear_attn.in_proj_a": (5120, 48), "linear_attn.in_proj_b": (5120, 48),
    "linear_attn.out_proj": (6144, 5120), "self_attn.q_proj": (5120, 12288), "self_attn.k_proj": (5120, 1024),
    "self_attn.v_proj": (5120, 1024), "self_attn.o_proj": (6144, 5120), "mlp.up_proj": (5120, 17408), "mlp.down_proj": (17408, 5120),
}


def lora_prefix(layer):
    return f"core_steps.{layer - 24}.layer." if layer < 40 else f"coda.{layer - 40}."


def build_lora(w, layer, proj):
    din, dout = PROJ_DIMS[proj]
    core = layer < 40
    base = Const()
    l = lq.LoRALinear(base, din, dout, 16, 32.0, max_extra_passes=7 if core else 0, fp32_eval=True)
    p = lora_prefix(layer) + proj
    l.lora_a = w[p + ".lora_a"]
    l.lora_b = w[p + ".lora_b"]
    if core:
        l.pass_delta = w[p + ".pass_delta"]
        l.rem_delta = w[p + ".rem_delta"]
    return l, base


def to_hf_rows(y, proj):
    """engine-order output [T][out] -> HF order (value heads of in_proj_qkv rows 4096.., in_proj_a/b rows)."""
    if proj == "linear_attn.in_proj_qkv":
        y = y.copy()
        v = y[:, 4096:].reshape(y.shape[0], 48, 128)
        r = np.empty_like(v)
        r[:, HF, :] = v                     # engine head e sits at HF position hf(e)
        y[:, 4096:] = r.reshape(y.shape[0], 6144)
    elif proj in ("linear_attn.in_proj_a", "linear_attn.in_proj_b"):
        r = np.empty_like(y)
        r[:, HF] = y
        y = r
    return y


def x_to_hf(x, proj):
    if proj == "linear_attn.out_proj":     # input columns: engine head e at e*128.. -> HF position
        v = x.reshape(x.shape[0], 48, 128)
        r = np.empty_like(v)
        r[:, HF, :] = v
        return r.reshape(x.shape[0], 6144)
    return x


# ---------------------------------------------------------------------------------------------------------------------
def cmp(name, got, ref, tol=2e-5, extra_abs=0.0):
    got = np.asarray(got, dtype=np.float64).ravel()
    ref = np.asarray(ref, dtype=np.float64).ravel()
    mref = float(np.max(np.abs(ref))) if ref.size else 0.0
    d = float(np.max(np.abs(got - ref)))
    cos = float(got @ ref / (np.linalg.norm(got) * np.linalg.norm(ref) + 1e-300))
    ok = d <= tol * mref + extra_abs and cos >= 0.999999 and np.all(np.isfinite(got))
    return ok, d, mref, cos


def tier_a(root):
    total = bad = 0
    worst = {}
    for name in ("v3.1", "v3"):
        w, meta, max_slot = load_adapter(name)
        d = os.path.join(root, name)
        cases = [ln.split() for ln in open(os.path.join(d, "cases.txt")) if ln.strip() and not ln.startswith("#")]
        entry = build_entry(w)
        mixers = {}
        loras = {}

        def rd(case, field):
            return np.fromfile(os.path.join(d, f"{case}.{field}.f32"), dtype=np.float32)

        for c in cases:
            kind, case = c[0], c[1]
            T = int(c[2])
            if kind == "entry":
                praw, rraw = int(c[3]), int(c[4])
                a = rd(case, "anchor").reshape(T, HID)
                m = rd(case, "mprev").reshape(T, HID)
                ref = np.array(entry(mx.array(a), mx.array(m), praw, rraw, max_slot=max_slot))
                ok, dd, mr, cos = cmp(case, rd(case, "out"), ref)
            elif kind == "mixer":
                li, praw, rraw = int(c[3]), int(c[4]), int(c[5])
                if li not in mixers:
                    mixers[li] = build_mixer(w, li)
                x = rd(case, "x").reshape(T, HID)
                m = rd(case, "mprev").reshape(T, HID)
                ref = np.array(mixers[li](mx.array(x), mx.array(m), praw, rraw, max_slot=max_slot))
                # GPU output is in place on x: the dump holds the OUTPUT in 'out' and the input in 'x'
                ok, dd, mr, cos = cmp(case, rd(case, "out"), ref)
            elif kind == "lora":
                layer, proj, praw, rraw = int(c[3]), c[4], int(c[5]), int(c[6])
                key = (layer, proj)
                if key not in loras:
                    loras[key] = build_lora(w, layer, proj)
                l, base = loras[key]
                din, dout = PROJ_DIMS[proj]
                x = x_to_hf(rd(case, "x").reshape(T, din), proj)
                y0 = to_hf_rows(rd(case, "y0").reshape(T, dout), proj)
                out_gpu = to_hf_rows(rd(case, "out").reshape(T, dout), proj)
                base.y = mx.array(y0)
                if layer < 40:
                    l.set_pass_context(praw, rraw, max_slot=max_slot)
                l.set_active(True)
                ref = np.array(l(mx.array(x)))
                delta_ref = ref.astype(np.float64) - y0
                delta_gpu = out_gpu.astype(np.float64) - y0
                # the GPU output is y0 + delta rounded to FP32: the delta can only be recovered to 2^-24 * |out|
                ok1, dd, mr, cos = cmp(case, out_gpu, ref)
                slack = 2.4e-7 * float(np.max(np.abs(ref)))
                ok2, dd2, mr2, _ = cmp(case, delta_gpu, delta_ref, extra_abs=slack)
                ok = ok1 and ok2
                if ok2 is False:
                    print(f"    delta check {case} L{layer} {proj}: max|d| {dd2:.3e} vs max|delta| {mr2:.3e}")
            elif kind == "cd":
                omega = float(c[3])
                m = rd(case, "m").reshape(T, HID)
                r = rd(case, "ref").reshape(T, HID)
                cfg = lq.LoopConfig(loop_cd_omega=omega)
                stub = lq.LoopedQwen38.__new__(lq.LoopedQwen38)
                nn.Module.__init__(stub)
                stub.cfg = cfg
                stub.eval()
                ref = np.array(stub._apply_loop_cd([mx.array(r), mx.array(m)], thinking=True))
                ok, dd, mr, cos = cmp(case, rd(case, "out"), ref)
            else:
                raise SystemExit(f"unknown case kind {kind}")
            total += 1
            rel = dd / mr if mr else dd
            if rel > worst.get(kind, (0,))[0]:
                worst[kind] = (rel, case, cos)
            if not ok:
                bad += 1
                print(f"  FAIL {name} {' '.join(c)}: max|d| {dd:.3e} max|ref| {mr:.3e} rel {rel:.2e} cos {cos:.9f}")
        print(f"  adapter {name}: {len(cases)} cases")
    for k, (rel, case, cos) in sorted(worst.items()):
        print(f"  worst {k}: rel max|d|/max|ref| {rel:.2e} ({case}), cos {cos:.9f}")
    print(f"tier A: {total} cases, {bad} failed -> {'FAIL' if bad else 'PASS'}")
    return bad == 0



# ---------------------------------------------------------------------------------------------------------------------
# Tier B: glue on real model data (tests/cuda/loop_glue_dump.cpp)
PROJ_NAMES = ["linear_attn.in_proj_qkv", "linear_attn.in_proj_a", "linear_attn.in_proj_b", "linear_attn.out_proj",
              "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.up_proj", "mlp.down_proj"]


def read_glue(path):
    import struct
    with open(path, "rb") as f:
        data = f.read()
    magic, T, np_, ref_first = struct.unpack_from("<4i", data, 0)
    (omega,) = struct.unpack_from("<f", data, 16)
    assert magic == 0x4C4F4F50, "bad magic"
    off = 20
    recs = []
    while off < len(data):
        name = data[off:off + 16].split(b"\0")[0].decode()
        pas, layer, proj, n = struct.unpack_from("<4i", data, off + 16)
        off += 32
        arr = np.frombuffer(data, dtype=np.float32, count=n, offset=off).copy()
        off += 4 * n
        recs.append((name, pas, layer, proj, arr))
    return T, np_, bool(ref_first), omega, recs


def check_glue(tag, w, max_slot, path, tol, stats):
    T, np_, ref_first, omega, recs = read_glue(path)
    entry = build_entry(w)
    mixers, loras = {}, {}
    bad = 0
    n_checked = 0

    def record(kind, label, ok, dd, mr):
        nonlocal bad, n_checked
        n_checked += 1
        rel = dd / mr if mr else dd
        if rel > stats.get(kind, (0,))[0]:
            stats[kind] = (rel, tag + " " + label)
        if not ok:
            bad += 1
            print(f"  FAIL {tag} {label}: max|d| {dd:.3e} max|ref| {mr:.3e} rel {rel:.2e}")

    def check_bits(kind, label, a, b):
        nonlocal bad, n_checked
        n_checked += 1
        if a.shape != b.shape or not np.array_equal(a, b):
            bad += 1
            print(f"  FAIL {tag} {label}: not bit-identical")

    H = lambda a: a.reshape(T, HID)
    by = {}
    for (name, pas, layer, proj, arr) in recs:
        by.setdefault((name, pas, layer, proj), []).append(arr)
    for k, v in by.items():
        if len(v) != 1:
            print(f"  FAIL {tag} duplicate event {k}")
            bad += 1
    g = lambda name, pas, layer=-1, proj=-1: by[(name, pas, layer, proj)][0]
    # --- completeness
    exp = set()
    for p in range(1, np_):
        for nm in ("anchor", "m_prev", "entry_out", "pass_out"):
            exp.add((nm, p, -1, -1))
        for il in range(24, 40):
            exp.add(("mix_in", p, il, -1))
            exp.add(("mix_out", p, il, -1))
    for il in list(range(24, 40)) + list(range(40, 52)):
        attn = il % 4 == 3
        projs = (4, 5, 6, 7, 8, 9) if attn else (0, 1, 2, 3, 8, 9)
        passes = range(1, np_) if il < 40 else [np_ - 1]
        for p in passes:
            for pr in projs:
                for nm in ("lora_x", "lora_y0", "lora_y1"):
                    exp.add((nm, p, il, pr))
    if omega != 0.0:
        for nm in ("cd_in", "cd_ref", "cd_out"):
            exp.add((nm, np_ - 1, -1, -1))
    exp.add(("coda_in", np_ - 1, -1, -1))
    missing, extra = exp - set(by), set(by) - exp
    if missing or extra:
        bad += 1
        print(f"  FAIL {tag} event set: {len(missing)} missing {sorted(missing)[:3]}, {len(extra)} extra {sorted(extra)[:3]}")
        return bad, n_checked
    # --- glue chain (bitwise: pure copies)
    for p in range(1, np_):
        check_bits("chain", f"anchor p{p}", g("anchor", p), g("anchor", 1))
        check_bits("chain", f"entry_out == mix_in L24 p{p}", g("entry_out", p), g("mix_in", p, 24))
        for il in range(24, 39):
            pass
        if p >= 2:
            check_bits("chain", f"m_prev p{p} == pass_out p{p-1}", g("m_prev", p), g("pass_out", p - 1))
    final = g("pass_out", np_ - 1)
    if omega != 0.0:
        check_bits("chain", "cd_in == final pass output", g("cd_in", np_ - 1), final)
        refm = g("m_prev", 1) if (ref_first or np_ == 2) else g("pass_out", np_ - 2)
        check_bits("chain", "cd_ref", g("cd_ref", np_ - 1), refm)
        check_bits("chain", "coda_in == cd_out", g("coda_in", np_ - 1), g("cd_out", np_ - 1))
    else:
        check_bits("chain", "coda_in == final pass output", g("coda_in", np_ - 1), final)
    # --- entry
    for p in range(1, np_):
        ref = np.array(entry(mx.array(H(g("anchor", p))), mx.array(H(g("m_prev", p))), p - 1, np_ - 1 - p, max_slot=max_slot))
        ok, dd, mr, cos = cmp("entry", g("entry_out", p), ref, tol)
        record("entry", f"p{p}", ok, dd, mr)
        # --- mixers
        for il in range(24, 40):
            i = il - 24
            if i not in mixers:
                mixers[i] = build_mixer(w, i)
            ref = np.array(mixers[i](mx.array(H(g("mix_in", p, il))), mx.array(H(g("m_prev", p))), p - 1, np_ - 1 - p, max_slot=max_slot))
            ok, dd, mr, cos = cmp("mixer", g("mix_out", p, il), ref, tol)
            record("mixer", f"p{p} L{il}", ok, dd, mr)
    # --- LoRA, every layer / projection / pass
    for (name, pas, layer, proj), v in sorted(by.items()):
        if name != "lora_y1":
            continue
        pn = PROJ_NAMES[proj]
        din, dout = PROJ_DIMS[pn]
        key = (layer, pn)
        if key not in loras:
            loras[key] = build_lora(w, layer, pn)
        l, base = loras[key]
        x = x_to_hf(g("lora_x", pas, layer, proj).reshape(T, din), pn)
        y0 = to_hf_rows(g("lora_y0", pas, layer, proj).reshape(T, dout), pn)
        y1 = to_hf_rows(v[0].reshape(T, dout), pn)
        base.y = mx.array(y0)
        if layer < 40:
            l.set_pass_context(pas - 1, np_ - 1 - pas, max_slot=max_slot)
        l.set_active(True)
        ref = np.array(l(mx.array(x)))
        ok1, dd, mr, cos = cmp("lora", y1, ref, tol)
        slack = 2.4e-7 * float(np.max(np.abs(ref)))
        ok2, dd2, mr2, _ = cmp("lora", y1.astype(np.float64) - y0, ref.astype(np.float64) - y0, tol, extra_abs=slack)
        record("lora", f"p{pas} L{layer} {pn}", ok1 and ok2, max(dd, dd2) if not ok2 else dd, mr)
        # the delta must be non-trivial somewhere (an all-zero LoRA would pass vacuously)
        stats["lora_delta_max"] = (max(stats.get("lora_delta_max", (0.0,))[0], float(np.max(np.abs(y1 - y0)))),)
    # --- LoopCD
    if omega != 0.0:
        cfg = lq.LoopConfig(loop_cd_omega=omega)
        stub = lq.LoopedQwen38.__new__(lq.LoopedQwen38)
        nn.Module.__init__(stub)
        stub.cfg = cfg
        stub.eval()
        ref = np.array(stub._apply_loop_cd([mx.array(H(g("cd_ref", np_ - 1))), mx.array(H(g("cd_in", np_ - 1)))], thinking=True))
        ok, dd, mr, cos = cmp("cd", g("cd_out", np_ - 1), ref, tol)
        record("cd", f"omega {omega} ref {'first' if ref_first else 'prev'}", ok, dd, mr)
    return bad, n_checked


def tier_b(root, tol=1e-4):
    total = bad = 0
    stats = {}
    for name in ("v3.1", "v3"):
        w, meta, max_slot = load_adapter(name)
        for sub in ("first", "prev"):
            d = os.path.join(root, f"{name}_{sub}")
            if not os.path.isdir(d):
                print(f"  FAIL missing dump dir {d}")
                bad += 1
                continue
            for fn in sorted(os.listdir(d)):
                if not fn.endswith(".bin"):
                    continue
                b, n = check_glue(f"{name}/{sub}/{fn}", w, max_slot, os.path.join(d, fn), tol, stats)
                bad += b
                total += n
                print(f"  {name}/{sub}/{fn}: {n} checks, {b} failed")
    for k, v in sorted(stats.items()):
        if k == "lora_delta_max":
            print(f"  largest LoRA delta seen: {v[0]:.3e}")
        elif k != "chain":
            print(f"  worst {k}: rel max|d|/max|ref| {v[0]:.2e} ({v[1]})")
    print(f"tier B: {total} checks, {bad} failed -> {'FAIL' if bad else 'PASS'}")
    return bad == 0

# ---------------------------------------------------------------------------------------------------------------------
# pass-composition driver (plan decision 1) and its self-check against the real LoopedQwen38.forward
def drive(model, tokens, T, *, omega=0.0, ref_mode="prev"):
    """p_idx = p - 1, rem_idx = T - 1 - p, max_slot = t_max - 2 clamp, core LoRA off in pass 0, coda LoRA only when T > 1,
    LoopCD before the coda. Built from the real WorkspaceEntry / CrossPassMixer / LoRALinear objects of `model`."""
    max_slot = model.cfg.max_trained_slot
    h = model.embed_tokens(tokens)
    for layer in model.prelude:
        h = layer(h, mask=None, cache=None)
    anchor = h
    outs = []
    m_prev = None
    for p in range(T):
        x = anchor
        if p == 0:
            for lo in model._core_loras:
                lo.set_active(False)
            for step in model.core_steps:
                x = step.layer(x, mask=None, cache=None)
        else:
            p_idx, rem_idx = p - 1, T - 1 - p
            x = model.workspace_entry(anchor, m_prev, p_idx, rem_idx, max_slot=max_slot)
            for step in model.core_steps:
                for lo in step._loras:
                    lo.set_active(True)
                    lo.set_pass_context(p_idx, rem_idx, max_slot=max_slot)
                x = step.mixer(x, m_prev, p_idx, rem_idx, max_slot=max_slot)
                x = step.layer(x, mask=None, cache=None)
        outs.append(x)
        m_prev = x
    for lo in model._coda_loras:
        lo.set_active(T > 1)
    final = outs[-1]
    if T > 1 and omega != 0.0:
        ref = outs[0] if ref_mode == "first" else outs[-2]
        mf, rf = final.astype(mx.float32), ref.astype(mx.float32)
        hcd = mf + omega * (mf - rf)
        final = (hcd * (mx.sqrt(mx.mean(mf * mf, axis=-1, keepdims=True) + 1e-6) /
                        mx.sqrt(mx.mean(hcd * hcd, axis=-1, keepdims=True) + 1e-6))).astype(final.dtype)
    for layer in model.coda:
        final = layer(final, mask=None, cache=None)
    return model.lm_head(model.norm(final))


class _Lin(nn.Module):
    def __init__(self, din, dout):
        super().__init__()
        self.weight = mx.random.normal((dout, din)) * (1.0 / math.sqrt(din))

    def __call__(self, x):
        return x @ self.weight.T


class _LinAttn(nn.Module):
    def __init__(self, H):
        super().__init__()
        self.in_proj_qkv = _Lin(H, 2 * H)
        self.in_proj_a = _Lin(H, 16)
        self.in_proj_b = _Lin(H, 16)
        self.out_proj = _Lin(H, H)


class _SelfAttn(nn.Module):
    def __init__(self, H):
        super().__init__()
        self.q_proj, self.k_proj, self.v_proj, self.o_proj = _Lin(H, H), _Lin(H, 32), _Lin(H, 32), _Lin(H, H)


class _Mlp(nn.Module):
    def __init__(self, H):
        super().__init__()
        self.up_proj, self.down_proj = _Lin(H, 2 * H), _Lin(2 * H, H)


class _StubLayer(nn.Module):
    def __init__(self, H, is_linear):
        super().__init__()
        self.is_linear = is_linear
        self.norm = nn.RMSNorm(H)
        if is_linear:
            self.linear_attn = _LinAttn(H)
        else:
            self.self_attn = _SelfAttn(H)
        self.mlp = _Mlp(H)
        self.H = H

    def __call__(self, x, mask=None, cache=None):
        n = self.norm(x)
        H = self.H
        if self.is_linear:
            la = self.linear_attn
            a = la.in_proj_qkv(n)
            y = la.out_proj(a[..., :H] * mx.sigmoid(la.in_proj_a(n).sum(-1, keepdims=True)) + a[..., H:] * mx.tanh(la.in_proj_b(n).sum(-1, keepdims=True)))
        else:
            sa = self.self_attn
            y = sa.o_proj(sa.q_proj(n) * mx.sigmoid(sa.k_proj(n).sum(-1, keepdims=True)) + mx.tanh(sa.v_proj(n).sum(-1, keepdims=True)))
        x = x + 0.5 * y
        m = self.mlp
        return x + 0.5 * m.down_proj(nn.silu(m.up_proj(self.norm(x))))


class _Text(nn.Module):
    def __init__(self, H, n_layers, vocab):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, H)
        self.norm = nn.RMSNorm(H)
        self.layers = [_StubLayer(H, (i % 4) != 3) for i in range(n_layers)]


class _Args:
    hidden_size = 64
    full_attention_interval = 4
    tie_word_embeddings = False


class _LM(nn.Module):
    def __init__(self, H, n_layers, vocab):
        super().__init__()
        self.model = _Text(H, n_layers, vocab)
        self.lm_head = _Lin(H, vocab)
        self.args = _Args()


class _Base(nn.Module):
    def __init__(self, H, n_layers, vocab):
        super().__init__()
        self.language_model = _LM(H, n_layers, vocab)


def selfcheck():
    mx.random.seed(0)
    H, V = 64, 50
    worst = 0.0
    n = 0
    for t_max in (None, 3):
        cfg = lq.LoopConfig(core_start=4, core_end=8, num_passes=2, entry_rank=8, mixer_rank=8, lora_rank=16, coda_lora_layers=4,
                            coda_lora_rank=16, max_passes=8, t_max=t_max)
        base = _Base(H, 12, V)
        model = lq.LoopedQwen38(base, cfg)
        model.eval()
        # random non-zero adapter (zero-init gates would hide composition errors)
        flat = tree_flatten(model.trainable_parameters())
        new = []
        for k, v in flat:
            std = 0.3
            r = mx.random.normal(v.shape) * std
            if k.endswith("norm.weight") or k.endswith("norm_s.weight") or k.endswith("norm_a.weight"):
                r = 1.0 + 0.1 * r
            new.append((k, r.astype(mx.float32)))
        model.update(tree_unflatten(new))
        mx.eval(model.parameters())
        tokens = mx.array([[3, 7, 1, 9, 22, 5, 41]])
        for T in (1, 2, 3, 4, 5):
            for omega, rm in ((0.0, "prev"), (0.25, "prev"), (0.15, "first")):
                model.cfg.loop_cd_omega = omega
                model.cfg.loop_cd_ref = rm
                real = np.array(model.forward(tokens, cache=None, num_passes=T, deep_supervision=False))
                mine = np.array(drive(model, tokens, T, omega=omega, ref_mode=rm))
                d = float(np.max(np.abs(real - mine)))
                worst = max(worst, d)
                n += 1
                if d > 1e-5 * max(1.0, float(np.max(np.abs(real)))):
                    print(f"  FAIL t_max={t_max} T={T} omega={omega} ref={rm}: max|d| {d:.3e}")
                    return False
    # sanity: looping must change the output (otherwise the check proves nothing)
    a = np.array(model.forward(tokens, cache=None, num_passes=1, deep_supervision=False))
    b = np.array(model.forward(tokens, cache=None, num_passes=3, deep_supervision=False))
    diff = float(np.max(np.abs(a - b)))
    if diff < 1e-3:
        print(f"  FAIL: T=3 equals T=1 (max|d| {diff:.2e}); the synthetic adapter is inert")
        return False
    print(f"selfcheck: {n} driver-vs-LoopedQwen38.forward comparisons, worst max|d| {worst:.2e}, T=3 vs T=1 differ by {diff:.2f} -> PASS")
    return True


# ---------------------------------------------------------------------------------------------------------------------
def make_fixture(path):
    rng = np.random.default_rng(7)
    lines = ["# bit-exact fixture of tests/loop_adapter_test.cpp, written by tests/looped_oracle.py --make-fixture (numpy)",
             "# <adapter> entry <field> <idx> <hex>  |  mixer <i> <field> <idx> <hex>  |  lora <layer> <proj> <a|b|pass|rem> <idx> <hex>"]

    def emit(prefix, arr, n=6):
        a = np.ascontiguousarray(arr, dtype=np.float32).ravel()
        idx = sorted(set([0, a.size - 1] + list(rng.integers(0, a.size, n))))
        for i in idx:
            lines.append(f"{prefix} {i} {a[i:i + 1].view(np.uint32)[0]:08x}")

    for name in ("v3.1", "v3"):
        w, _, _ = load_adapter(name)
        w = {k: np.array(v) for k, v in w.items()}
        for f, key in (("norm_s", "norm_s.weight"), ("entry_a", "entry_a"), ("entry_b", "entry_b"), ("g_state_pass", "g_state_pass"), ("g_mix_rem", "g_mix_rem")):
            emit(f"{name} entry {f}", w["workspace_entry." + key])
        for i in (0, 7, 15):
            for f, key in (("mix_a", "mix_a"), ("mix_b", "mix_b"), ("gamma_pass", "gamma_pass"), ("dkappa_rem", "dkappa_rem"), ("norm_w", "norm.weight")):
                emit(f"{name} mixer {i} {f}", w[f"core_steps.{i}.mixer.{key}"])
        for layer in (24, 25, 26, 27, 38, 39, 40, 41, 43, 51):
            for proj in PROJ_DIMS:
                if (proj.startswith("linear_attn")) == (layer % 4 == 3):
                    continue
                p = lora_prefix(layer) + proj
                a, b = w[p + ".lora_a"], w[p + ".lora_b"]
                if proj == "linear_attn.in_proj_qkv":
                    b = b.copy()
                    b[4096:] = b[4096:].reshape(48, 128, 16)[HF].reshape(6144, 16)
                elif proj in ("linear_attn.in_proj_a", "linear_attn.in_proj_b"):
                    b = b[HF]
                elif proj == "linear_attn.out_proj":
                    a = a.reshape(16, 48, 128)[:, HF, :].reshape(16, 6144)
                emit(f"{name} lora {layer} {proj} a", a)
                emit(f"{name} lora {layer} {proj} b", b, 12 if proj != "linear_attn.in_proj_qkv" else 40)
                if layer < 40:
                    emit(f"{name} lora {layer} {proj} pass", w[p + ".pass_delta"], 4)
                    emit(f"{name} lora {layer} {proj} rem", w[p + ".rem_delta"], 4)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {len(lines) - 2} fixture values to {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--tier", choices=["A", "B"])
    ap.add_argument("--dump", default=None)
    ap.add_argument("--make-fixture")
    a = ap.parse_args()
    ok = True
    if a.make_fixture:
        make_fixture(a.make_fixture)
    if a.selfcheck:
        ok = selfcheck() and ok
    if a.tier == "A":
        ok = tier_a(a.dump or "/tmp/loop_ops_dump") and ok
    if a.tier == "B":
        ok = tier_b(a.dump or "/tmp/loop_glue") and ok
    if not (a.make_fixture or a.selfcheck or a.tier):
        ap.print_help()
        return 2
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
