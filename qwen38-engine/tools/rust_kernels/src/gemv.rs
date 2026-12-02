//! PTQ1_0 lane-per-group decode GEMV (T = 1, activations staged in shared memory), a line-by-line port of
//! gemv_ptq1_0_kernel_lpg<1, true, NM> (src/cuda/ternary_gemv.cu). Same group order per lane, same integer dot, same FP32 order.
use crate::intr::*;

// forced full unrolling with literal indices (the NVVM / LLVM unroll heuristics left `dg` in local memory in the rust-cuda route)
macro_rules! rep2 { ($i:ident, $b:block) => {{ { let $i = 0usize; $b } { let $i = 1usize; $b } }}; }
macro_rules! rep4 { ($i:ident, $b:block) => {{ rep2!($i, $b); { let $i = 2usize; $b } { let $i = 3usize; $b } }}; }
macro_rules! rep5 { ($i:ident, $b:block) => {{ rep4!($i, $b); { let $i = 4usize; $b } }}; }
macro_rules! rep8 { ($i:ident, $b:block) => {{ rep4!($i, $b); { let $i = 4usize; $b } { let $i = 5usize; $b } { let $i = 6usize; $b } { let $i = 7usize; $b } }}; }

const LPG_LPR: u32 = 8;
const LPG_RPB: i32 = (32 / LPG_LPR as i32) * 8; // 32 rows per block tile
const ASTRIDE: u32 = 144;
const GROUP_BYTES: usize = 28;

#[inline(always)]
unsafe fn dec5(w: u32) -> [u32; 5] {
    let mut lo = w & 0x00FF00FF;
    let mut hi = (w >> 8) & 0x00FF00FF;
    let mut o = [0u32; 5];
    rep5!(s, {
        lo = times3(lo);
        hi = times3(hi);
        o[s] = prmt::<0x7351>(lo, hi);
        lo &= 0x00FF00FF;
        hi &= 0x00FF00FF;
    });
    o
}

#[inline(always)]
pub unsafe fn lpg_t1<const NM: usize, const FUSED: bool>(w: [*const u8; 3], y: [*mut f32; 3], outs: [i32; 3], inn: i32, qx: *const i8, dx: *const f32) {
    let g_n = (inn / 128) as u32;
    let nb = (inn / 32) as u32;
    let base = smem_base();
    let sa = base;
    let sdx = base + g_n * ASTRIDE;
    let sqs = sdx + nb * 4;
    let tid = tid_x();
    let bd = ntid_x();
    if FUSED {
        // one pass: the int4 each thread stages also feeds the block sums (G % 4 == 0 keeps the trip count warp-uniform)
        let mut i = tid;
        while i < g_n * 8 {
            let g = i >> 3;
            let k = i & 7;
            let v = ldg_v4((qx as *const u32).add(i as usize * 4));
            sts_v4(sa + g * ASTRIDE + k * 16, v);
            let mut s = 0i32;
            s = dp4a(v[0], 0x01010101, s); s = dp4a(v[1], 0x01010101, s); s = dp4a(v[2], 0x01010101, s); s = dp4a(v[3], 0x01010101, s);
            s += shfl_xor_u32(s as u32, 1) as i32;
            if i & 1 == 0 {
                sts_u32(sqs + (i >> 1) * 4, s as u32);
                sts_u32(sdx + (i >> 1) * 4, ldg_f32(dx.add((i >> 1) as usize)).to_bits());
            }
            i += bd;
        }
    } else {
    // stage activations: group g, 16-byte piece k -> sa + g*144 + k*16
    let mut i = tid;
    while i < g_n * 8 {
        let g = i >> 3;
        let k = i & 7;
        let v = ldg_v4(qx.add((g * 128 + k * 16) as usize) as *const u32);
        sts_v4(sa + g * ASTRIDE + k * 16, v);
        i += bd;
    }
    let mut i = tid;
    while i < nb {
        let p = qx.add((i * 32) as usize) as *const u32;
        let u = ldg_v4(p);
        let v = ldg_v4(p.add(4));
        let mut sum = 0i32;
        sum = dp4a(u[0], 0x01010101, sum); sum = dp4a(u[1], 0x01010101, sum); sum = dp4a(u[2], 0x01010101, sum); sum = dp4a(u[3], 0x01010101, sum);
        sum = dp4a(v[0], 0x01010101, sum); sum = dp4a(v[1], 0x01010101, sum); sum = dp4a(v[2], 0x01010101, sum); sum = dp4a(v[3], 0x01010101, sum);
        let d = ldg_f32(dx.add(i as usize));
        sts_u32(sqs + i * 4, sum as u32);
        sts_u32(sdx + i * 4, d.to_bits());
        i += bd;
    }
    }
    bar_sync();

    let warp = tid >> 5;
    let lane = tid & 31;
    let rsub = (lane / LPG_LPR) as i32;
    let lsub = lane % LPG_LPR;
    let total = if NM == 1 { outs[0] } else if NM == 2 { outs[0] + outs[1] } else { outs[0] + outs[1] + outs[2] };
    let grid = nctaid_x() as i32;
    let mut rb = ctaid_x() as i32 * LPG_RPB;
    while rb < total {
        let mut mi = 0usize;
        let mut mbase = 0i32;
        if NM > 1 && rb >= outs[0] { mi = 1; mbase = outs[0]; }
        if NM > 2 && rb >= outs[0] + outs[1] { mi = 2; mbase = outs[0] + outs[1]; }
        let wm = if mi == 0 { w[0] } else if mi == 1 { w[if NM > 1 { 1 } else { 0 }] } else { w[if NM > 2 { 2 } else { 0 }] };
        let ym = if mi == 0 { y[0] } else if mi == 1 { y[if NM > 1 { 1 } else { 0 }] } else { y[if NM > 2 { 2 } else { 0 }] };
        let out = if mi == 0 { outs[0] } else if mi == 1 { outs[if NM > 1 { 1 } else { 0 }] } else { outs[if NM > 2 { 2 } else { 0 }] };
        let row = rb - mbase + (warp as i32) * (32 / LPG_LPR as i32) + rsub;
        let live = row < out;
        let wrow = wm.add((if live { row } else { 0 }) as usize * g_n as usize * GROUP_BYTES);
        let mut acc = 0.0f32;
        let mut g = lsub;
        while g < g_n {
            let wp = wrow.add(g as usize * GROUP_BYTES) as *const u32;
            let w0 = ldg_u32(wp); let w1 = ldg_u32(wp.add(1)); let w2 = ldg_u32(wp.add(2)); let w3 = ldg_u32(wp.add(3));
            let w4 = ldg_u32(wp.add(4)); let w5 = ldg_u32(wp.add(5)); let w6 = ldg_u32(wp.add(6));
            let d = f16_cvt(w6 >> 16);
            let mut dg = [0u32; 32];
            let ws = [w0, w1, w2, w3];
            rep4!(j, {
                let o = dec5(ws[j]);
                rep5!(s, { dg[j + 4 * s] = o[s]; });
            });
            let o = dec5(w4);
            rep5!(s, { dg[20 + 2 * s] = o[s]; });
            let o = dec5(w5);
            rep5!(s, { dg[21 + 2 * s] = o[s]; });
            let mut m = prmt::<0x4140>(w6, 0);
            let mut tq = [0u32; 4];
            rep4!(s, { m = times3(m); tq[s] = m; m &= 0x00FF00FF; });
            dg[30] = prmt::<0x7531>(tq[0], tq[1]);
            dg[31] = prmt::<0x7531>(tq[2], tq[3]);

            let ap = sa + g * ASTRIDE;
            let mut ib = [0i32; 4];
            rep4!(b, { ib[b] = -(lds_u32(sqs + (4 * g + b as u32) * 4) as i32); });
            rep8!(q, {
                let av = lds_v4(ap + q as u32 * 16);
                let k = q >> 1;
                ib[k] = dp4a(dg[4 * q], av[0], ib[k]);
                ib[k] = dp4a(dg[4 * q + 1], av[1], ib[k]);
                ib[k] = dp4a(dg[4 * q + 2], av[2], ib[k]);
                ib[k] = dp4a(dg[4 * q + 3], av[3], ib[k]);
            });
            let dxp = sdx + 4 * g * 4;
            let mut sg = lds_f32(dxp) * (ib[0] as f32);
            sg = fma(lds_f32(dxp + 4), ib[1] as f32, sg);
            sg = fma(lds_f32(dxp + 8), ib[2] as f32, sg);
            sg = fma(lds_f32(dxp + 12), ib[3] as f32, sg);
            acc = fma(d, sg, acc);
            g += LPG_LPR;
        }
        let mut v = acc;
        v += shfl_xor_f32(v, 1);
        v += shfl_xor_f32(v, 2);
        v += shfl_xor_f32(v, 4);
        if lsub == 0 && live { *ym.add(row as usize) = v; }
        rb += grid * LPG_RPB;
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn rk_lpg_t1_nm1(w0: *const u8, w1: *const u8, w2: *const u8, y0: *mut f32, y1: *mut f32, y2: *mut f32,
                                               o0: i32, o1: i32, o2: i32, inn: i32, qx: *const i8, dx: *const f32) {
    lpg_t1::<1, false>([w0, w1, w2], [y0, y1, y2], [o0, o1, o2], inn, qx, dx)
}
#[no_mangle]
pub unsafe extern "ptx-kernel" fn rk_lpg_t1f_nm1(w0: *const u8, w1: *const u8, w2: *const u8, y0: *mut f32, y1: *mut f32, y2: *mut f32,
                                               o0: i32, o1: i32, o2: i32, inn: i32, qx: *const i8, dx: *const f32) {
    lpg_t1::<1, true>([w0, w1, w2], [y0, y1, y2], [o0, o1, o2], inn, qx, dx)
}
#[no_mangle]
pub unsafe extern "ptx-kernel" fn rk_lpg_t1_nm2(w0: *const u8, w1: *const u8, w2: *const u8, y0: *mut f32, y1: *mut f32, y2: *mut f32,
                                               o0: i32, o1: i32, o2: i32, inn: i32, qx: *const i8, dx: *const f32) {
    lpg_t1::<2, false>([w0, w1, w2], [y0, y1, y2], [o0, o1, o2], inn, qx, dx)
}
#[no_mangle]
pub unsafe extern "ptx-kernel" fn rk_lpg_t1f_nm2(w0: *const u8, w1: *const u8, w2: *const u8, y0: *mut f32, y1: *mut f32, y2: *mut f32,
                                               o0: i32, o1: i32, o2: i32, inn: i32, qx: *const i8, dx: *const f32) {
    lpg_t1::<2, true>([w0, w1, w2], [y0, y1, y2], [o0, o1, o2], inn, qx, dx)
}
#[no_mangle]
pub unsafe extern "ptx-kernel" fn rk_lpg_t1_nm3(w0: *const u8, w1: *const u8, w2: *const u8, y0: *mut f32, y1: *mut f32, y2: *mut f32,
                                               o0: i32, o1: i32, o2: i32, inn: i32, qx: *const i8, dx: *const f32) {
    lpg_t1::<3, false>([w0, w1, w2], [y0, y1, y2], [o0, o1, o2], inn, qx, dx)
}
#[no_mangle]
pub unsafe extern "ptx-kernel" fn rk_lpg_t1f_nm3(w0: *const u8, w1: *const u8, w2: *const u8, y0: *mut f32, y1: *mut f32, y2: *mut f32,
                                               o0: i32, o1: i32, o2: i32, inn: i32, qx: *const i8, dx: *const f32) {
    lpg_t1::<3, true>([w0, w1, w2], [y0, y1, y2], [o0, o1, o2], inn, qx, dx)
}
