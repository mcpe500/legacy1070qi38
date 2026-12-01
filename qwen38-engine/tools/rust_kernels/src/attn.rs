//! iso3 decode attention v2 (T <= 8, dense, no sideband), a port of attention_kernel_decode_iso3<false> (src/cuda/ops.cu).
//! Every FP32 op is written through the .rn-less asm helpers in the order and grouping of nvcc's PTX so ptxas makes the same
//! contraction decisions: the output is bit-identical to the CUDA kernel (checked on real model data by QWEN_RUST_CHECK=1).
use crate::intr::*;
use crate::tables::*;

const NH: i32 = 24;
const NKV: u32 = 4;
const HD: i32 = 256;
const QG: usize = 6;
const NEG_INF: f32 = f32::NEG_INFINITY;

/// Forced full unrolling with literal indices (LLVM's unroll heuristics gave 655 us .. 2379 us for the same source, see EXPERIMENT-LOG E-RK).
macro_rules! rep2 { ($i:ident, $b:block) => {{ { let $i = 0usize; $b } { let $i = 1usize; $b } }}; }
macro_rules! rep4 { ($i:ident, $b:block) => {{ rep2!($i, $b); { let $i = 2usize; $b } { let $i = 3usize; $b } }}; }
macro_rules! rep6 { ($i:ident, $b:block) => {{ rep4!($i, $b); { let $i = 4usize; $b } { let $i = 5usize; $b } }}; }
macro_rules! rep8 { ($i:ident, $b:block) => {{ rep4!($i, $b); { let $i = 4usize; $b } { let $i = 5usize; $b } { let $i = 6usize; $b } { let $i = 7usize; $b } }}; }


/// f16 bits -> f32 with integer ops (src/common/f16bits.hpp f16_to_f32, finite and special cases).
#[inline(always)]
unsafe fn f16_soft(h: u32) -> f32 {
    if !cfg!(swcvt) { return f16_cvt(h); }
    let sign = (h & 0x8000) << 16;
    let e = (h >> 10) & 0x1F;
    let mut m = h & 0x3FF;
    let out;
    if e == 0 {
        if m == 0 { out = sign; } else {
            let mut s = 0u32;
            while m & 0x400 == 0 { m <<= 1; s += 1; }
            out = sign | ((113 - s) << 23) | ((m & 0x3FF) << 13);
        }
    } else if e == 31 { out = sign | 0x7F800000 | (m << 13); } else { out = sign | ((e + 112) << 23) | (m << 13); }
    f32::from_bits(out)
}

#[inline(always)]
unsafe fn codes8(blk: *const u8, gi0: u32, cb: u32) -> [f32; 8] {
    let qs = ldg_u16(blk.add(2 + gi0 as usize) as *const u16);
    let sg = ldg_u8(blk.add(34 + (gi0 >> 1) as usize));
    let mut c = [0f32; 8];
    rep4!(p, {
        let e = ((qs >> (4 * p as u32)) & 15) | (((sg >> (2 * p as u32)) & 3) << 4);
        let v = lds_v2(cb + e * 8);
        c[2 * p] = f32::from_bits(v[0]);
        c[2 * p + 1] = f32::from_bits(v[1]);
    });
    c
}

/// v[(lane >> 2) & 7] summed over the 32 lanes (reduce_scatter8 of ops.cu).
#[inline(always)]
unsafe fn reduce_scatter8(v: [f32; 8], lane: u32) -> f32 {
    let b4 = lane & 16 != 0; let b3 = lane & 8 != 0; let b2 = lane & 4 != 0;
    let mut a = [0f32; 4];
    rep4!(i, {
        let send = if b4 { v[i] } else { v[i + 4] };
        let keep = if b4 { v[i + 4] } else { v[i] };
        a[i] = fadd(keep, shfl_xor_f32(send, 16));
    });
    let mut c = [0f32; 2];
    rep2!(i, {
        let send = if b3 { a[i] } else { a[i + 2] };
        let keep = if b3 { a[i + 2] } else { a[i] };
        c[i] = fadd(keep, shfl_xor_f32(send, 8));
    });
    let send = if b2 { c[0] } else { c[1] };
    let keep = if b2 { c[1] } else { c[0] };
    let mut e = fadd(keep, shfl_xor_f32(send, 4));
    e = fadd(e, shfl_xor_f32(e, 1));
    e = fadd(e, shfl_xor_f32(e, 2));
    e
}

/// M^T-side rotation of the query (nvcc op order). q0..q3 already scaled; t* are the raw table values (px = -tx ...).
#[inline(always)]
unsafe fn rot_q(q0: f32, q1: f32, q2: f32, q3: f32, w: f32, tx: f32, ty: f32, tz: f32) -> [f32; 4] {
    let s = fsub(fmul(q0, w), fmul(q1, tx));
    let s = fsub(s, fmul(q2, ty));
    let o0 = fsub(s, fmul(q3, tz));
    let a = fma(q1, w, fmul(q0, tx));
    let c = fsub(a, fmul(q2, tz));
    let o1 = fma(q3, ty, c);
    let b = fma(q2, w, fma(q1, tz, fmul(q0, ty)));
    let o2 = fsub(b, fmul(q3, tx));
    let s = fsub(fmul(q0, tz), fmul(q1, ty));
    let a = fma(q2, tx, s);
    let o3 = fma(q3, w, a);
    [o0, o1, o2, o3]
}

/// o = M o' (output rotation, nvcc op order); px, py, pz are the negated table values.
#[inline(always)]
unsafe fn rot_o(c0: f32, c1: f32, c2: f32, c3: f32, w: f32, px: f32, py: f32, pz: f32) -> [f32; 4] {
    let s = fsub(fmul(c0, w), fmul(c1, px));
    let s = fsub(s, fmul(c2, py));
    let o0 = fsub(s, fmul(c3, pz));
    let a = fma(c1, w, fmul(c0, px));
    let b = fma(c3, py, a);
    let o1 = fsub(b, fmul(c2, pz));
    let w2 = fsub(fmul(c2, w), fmul(c3, px));
    let x = fma(c0, py, w2);
    let o2 = fma(c1, pz, x);
    let a = fma(c3, w, fmul(c2, px));
    let c = fsub(a, fmul(c1, py));
    let o3 = fma(c0, pz, c);
    [o0, o1, o2, o3]
}

#[inline(always)]
unsafe fn vstep(p: i32, j0: i32, vc: *const u8, g: u32, hf: u32, gi0: u32, cb: u32, pr: &[[f32; QG]; 2], o: &mut [[f32; 8]; QG]) {
    let ja = (j0 + p) as usize;
    let vb = vc.add((ja * 8 + (g * 2 + hf) as usize) * 50);
    let cv = codes8(vb, gi0, cb);
    let nm = f16_soft(ldg_u16(vb as *const u16));
    let src = ((p & 7) * 4) as u32;
    rep6!(r, {
        let w = fmul(f32::from_bits(shfl_idx_u32((if p < 8 { pr[0][r] } else { pr[1][r] }).to_bits(), src)), nm);
        rep8!(k, { o[r][k] = fma(w, cv[k], o[r][k]); });
    });
}

#[inline(always)]
unsafe fn tile<const FULL: bool>(j0: i32, je: i32, kc: *const u8, vc: *const u8, g: u32, hf: u32, gi0: u32, lane: u32, cb: u32,
                                 q: &[[f32; 8]; QG], o: &mut [[f32; 8]; QG], m: &mut [f32; QG], l: &mut [f32; QG]) {
    let mut s = [[0f32; QG]; 2];
    rep2!(c, {
        let mut pv = [[0f32; 8]; QG];
        rep8!(pp, {
            let j = j0 + (c * 8 + pp) as i32;
            let mut cv = [0f32; 8];
            let mut nm = 0f32;
            if FULL || j < je {
                let kb = kc.add(((j as usize) * 8 + (g * 2 + hf) as usize) * 50);
                cv = codes8(kb, gi0, cb);
                nm = f16_soft(ldg_u16(kb as *const u16));
            }
            rep6!(r, {
                let mut d = fma(q[r][0], cv[0], fmul(q[r][1], cv[1]));
                rep6!(k, { d = fma(q[r][k + 2], cv[k + 2], d); });
                pv[r][pp] = fmul(d, nm);
            });
        });
        let jo = j0 + (c * 8) as i32 + ((lane >> 2) & 7) as i32;
        let ok = FULL || jo < je;
        rep6!(r, {
            let v = reduce_scatter8(pv[r], lane);
            s[c][r] = if ok { v } else { NEG_INF };
        });
    });
    let mut pr = [[0f32; QG]; 2];
    rep6!(r, {
        let mut tm = fmax(s[0][r], s[1][r]);
        tm = fmax(tm, shfl_xor_f32(tm, 4));
        tm = fmax(tm, shfl_xor_f32(tm, 8));
        tm = fmax(tm, shfl_xor_f32(tm, 16));
        let mn = fmax(m[r], tm);
        pr[0][r] = expf(fsub(s[0][r], mn));
        pr[1][r] = expf(fsub(s[1][r], mn));
        let mut ts = fadd(pr[0][r], pr[1][r]);
        ts = fadd(ts, shfl_xor_f32(ts, 4));
        ts = fadd(ts, shfl_xor_f32(ts, 8));
        ts = fadd(ts, shfl_xor_f32(ts, 16));
        let corr = expf(fsub(m[r], mn));
        l[r] = fma(l[r], corr, ts);
        m[r] = mn;
        rep8!(k, { o[r][k] = fmul(o[r][k], corr); });
    });
    if cfg!(noV) { return; }
    if FULL {
        let mut pq = 0;
        while pq < 4 {
            rep4!(u, { vstep(pq * 4 + u as i32, j0, vc, g, hf, gi0, cb, &pr, o); });
            pq += 1;
        }
    } else {
        let nv = core::cmp::min(16, je - j0);
        let mut p = 0;
        while p < nv { vstep(p, j0, vc, g, hf, gi0, cb, &pr, o); p += 1; }
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn rk_attn_dec_iso3(qbuf: *const f32, kc: *const u8, vc: *const u8, part: *mut f32, pos0_in: i32, pos_dev: *const i32, nsl: i32) {
    let cb = smem_base(); // 64 x float2 codebook pairs
    let mut pos0 = pos0_in;
    if !pos_dev.is_null() { pos0 = ld_u32(pos_dev as *const u32) as i32; }
    let tid = tid_x();
    let warp = tid >> 5;
    let lane = tid & 31;
    if tid < 64 {
        let e = tid as usize;
        let a = ISO3_CODEBOOK[(e & 3) | (((e >> 4) & 1) << 2)];
        let b = ISO3_CODEBOOK[((e >> 2) & 3) | (((e >> 5) & 1) << 2)];
        sts_v2(cb + tid * 8, [a.to_bits(), b.to_bits()]);
    }
    bar_sync();
    let bx = ctaid_x();
    let t = (bx / NKV) as i32;
    let g = bx % NKV;
    let sl = (ctaid_y() * 4 + warp) as i32;
    let n = pos0 + t + 1;
    let total = n;
    let chunk = (idiv(total + nsl - 1, nsl) + 15) / 16 * 16;
    let top = n;
    let js = core::cmp::min(top, sl * chunk);
    let je = core::cmp::min(top, js + chunk);
    let hf = lane >> 4;
    let gi0 = (2 * lane) & 31;
    let kq_scale = 0.0625f32; // 1 / sqrtf(256)
    let mut pw = [0f32; 2]; let mut tx = [0f32; 2]; let mut ty = [0f32; 2]; let mut tz = [0f32; 2];
    let mut px = [0f32; 2]; let mut py = [0f32; 2]; let mut pz = [0f32; 2];
    rep2!(k, {
        let gi = (gi0 as usize) + k;
        pw[k] = ISO3_QUAT_W[gi]; tx[k] = ISO3_QUAT_X[gi]; ty[k] = ISO3_QUAT_Y[gi]; tz[k] = ISO3_QUAT_Z[gi];
        px[k] = fneg(tx[k]); py[k] = fneg(ty[k]); pz[k] = fneg(tz[k]);
    });
    let mut q = [[0f32; 8]; QG];
    let mut o = [[0f32; 8]; QG];
    let mut m = [NEG_INF; QG];
    let mut l = [0f32; QG];
    rep6!(r, {
        let qp = qbuf.add(((t as usize) * NH as usize + (g as usize) * QG + r) * HD as usize + (lane as usize) * 8) as *const u32;
        let a = ldg_v4(qp);
        let b = ldg_v4(qp.add(4));
        let v = [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]];
        rep2!(k, {
            let q0 = fmul(f32::from_bits(v[4 * k]), kq_scale);
            let q1 = fmul(f32::from_bits(v[4 * k + 1]), kq_scale);
            let q2 = fmul(f32::from_bits(v[4 * k + 2]), kq_scale);
            let q3 = fmul(f32::from_bits(v[4 * k + 3]), kq_scale);
            let rq = rot_q(q0, q1, q2, q3, pw[k], tx[k], ty[k], tz[k]);
            q[r][4 * k] = rq[0]; q[r][4 * k + 1] = rq[1]; q[r][4 * k + 2] = rq[2]; q[r][4 * k + 3] = rq[3];
        });
    });
    let mut j0 = js;
    while j0 + 16 <= je { tile::<true>(j0, je, kc, vc, g, hf, gi0, lane, cb, &q, &mut o, &mut m, &mut l); j0 += 16; }
    if j0 < je { tile::<false>(j0, je, kc, vc, g, hf, gi0, lane, cb, &q, &mut o, &mut m, &mut l); }
    rep6!(r, {
        let dst = part.add((((t as usize) * NH as usize + (g as usize) * QG + r) * nsl as usize + sl as usize) * (HD as usize + 2));
        let mut out = [0f32; 8];
        rep2!(k, {
            let ro = rot_o(o[r][4 * k], o[r][4 * k + 1], o[r][4 * k + 2], o[r][4 * k + 3], pw[k], px[k], py[k], pz[k]);
            out[4 * k] = ro[0]; out[4 * k + 1] = ro[1]; out[4 * k + 2] = ro[2]; out[4 * k + 3] = ro[3];
        });
        let d8 = dst.add(2 + (lane as usize) * 8);
        rep8!(k, { *d8.add(k) = out[k]; });
        if lane == 0 {
            *dst = if js < je { m[r] } else { NEG_INF };
            *dst.add(1) = l[r];
        }
    });
}
