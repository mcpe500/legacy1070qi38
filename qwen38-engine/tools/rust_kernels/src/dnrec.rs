//! DeltaNet gated delta rule decode kernel (T tokens, one value head per block, thread j owns column j of the 128 x 128 state), a port of
//! dn_rec_kernel<VOL> (src/cuda/ops.cu). Same recurrence, same op order as nvcc's PTX: bit-identical to the CUDA kernel and to dn_rec_kernel_ref.
use crate::intr::*;

const DH: usize = 128;
const VH: usize = 48;
const QKH: usize = 16;
const CONV_CH: usize = 10240;

macro_rules! rep2 { ($i:ident, $b:block) => {{ { let $i = 0usize; $b } { let $i = 1usize; $b } }}; }
macro_rules! rep4 { ($i:ident, $b:block) => {{ rep2!($i, $b); { let $i = 2usize; $b } { let $i = 3usize; $b } }}; }
macro_rules! rep8 { ($i:ident, $b:block) => {{ rep4!($i, $b); { let $i = 4usize; $b } { let $i = 5usize; $b } { let $i = 6usize; $b } { let $i = 7usize; $b } }}; }
macro_rules! rep16 { ($i:ident, $b:block) => {{ rep8!($i, $b); { let $i = 8usize; $b } { let $i = 9usize; $b } { let $i = 10usize; $b } { let $i = 11usize; $b }
    { let $i = 12usize; $b } { let $i = 13usize; $b } { let $i = 14usize; $b } { let $i = 15usize; $b } }}; }
macro_rules! rep128 { ($i:ident, $b:block) => {{ rep16!(hi, { rep8!(lo, { let $i = hi * 8 + lo; $b }); }); }}; }

#[inline(always)]
unsafe fn warp_sum(mut v: f32) -> f32 {
    v = fadd(v, shfl_xor_f32(v, 16)); v = fadd(v, shfl_xor_f32(v, 8)); v = fadd(v, shfl_xor_f32(v, 4));
    v = fadd(v, shfl_xor_f32(v, 2)); v = fadd(v, shfl_xor_f32(v, 1));
    v
}
/// block_sum of ops.cu for 128 threads (4 warps), red = 8 floats in shared memory.
#[inline(always)]
unsafe fn block_sum(v: f32, red: u32, tid: u32) -> f32 {
    let v = warp_sum(v);
    bar_sync();
    if tid & 31 == 0 { sts_f32(red + (tid >> 5) * 4, v); }
    bar_sync();
    let mut r = 0f32;
    r = fadd(r, lds_f32(red)); r = fadd(r, lds_f32(red + 4)); r = fadd(r, lds_f32(red + 8)); r = fadd(r, lds_f32(red + 12));
    r
}

#[inline(always)]
unsafe fn silu(x: f32) -> f32 {
    // x / (1 + expf(-x)), 1 + e contracted to an fma by nvcc
    let nx = fneg(x);
    let e = expf_parts(nx);
    fdiv_rn(x, fma(e.0, e.1, 1.0))
}

#[inline(always)]
unsafe fn dn_rec<const VOL: bool>(conv_out: *const f32, gate: *const f32, beta: *const f32, z: *const f32, ssm_norm: *const f32, state_t: *mut f32,
                                  attn_o: *mut f32, t_n: i32, eps: f32) {
    let base = smem_base();
    let qn = base; let kn = base + 512; let red = base + 1024;
    let h = ctaid_x() as usize;
    let j = tid_x();
    let ju = j as usize;
    let hk = h % QKH;
    let mt = state_t.add(h * DH * DH);
    let mut col = [0f32; DH];
    rep128!(i, { col[i] = ld_f32(mt.add(i * DH + ju)); });
    let mut t = 0i32;
    while t < t_n {
        let row = conv_out.add(t as usize * CONV_CH);
        let qv = ld_f32(row.add(hk * DH + ju));
        let kv = ld_f32(row.add(QKH * DH + hk * DH + ju));
        let vj = ld_f32(row.add(2 * QKH * DH + h * DH + ju));
        let sq = block_sum(fmul(qv, qv), red, j);
        let sk = block_sum(fmul(kv, kv), red, j);
        let iq = frcp_rn(fmax(fsqrt_rn(sq), eps));
        let ik = frcp_rn(fmax(fsqrt_rn(sk), eps));
        sts_f32(qn + j * 4, fmul(qv, iq));
        sts_f32(kn + j * 4, fmul(kv, ik));
        bar_sync();
        let ex = expf(ld_f32(gate.add(t as usize * VH + h)));
        let b = ld_f32(beta.add(t as usize * VH + h));
        let mut dot = 0f32;
        rep128!(i, {
            let m = fmul(col[i], ex);
            col[i] = m;
            dot = fma(m, lds_f32(kn + i as u32 * 4), dot);
        });
        let delta = fmul(b, fsub(vj, dot));
        let mut o = 0f32;
        rep128!(i, {
            let kk = if VOL { lds_f32_vol(kn + i as u32 * 4) } else { lds_f32(kn + i as u32 * 4) };
            let m = fma(delta, kk, col[i]);
            col[i] = m;
            o = fma(m, lds_f32(qn + i as u32 * 4), o);
        });
        o = fmul(o, f32::from_bits(0x3DB504F3));
        let ms = block_sum(fmul(o, o), red, j);
        let rs = frcp_rn(fsqrt_rn(fma(ms, f32::from_bits(0x3C000000), eps)));
        let zz = ld_f32(z.add(t as usize * (VH * DH) + h * DH + ju));
        let v = fmul(fmul(fmul(o, rs), ld_f32(ssm_norm.add(ju))), silu(zz));
        *attn_o.add(t as usize * (VH * DH) + h * DH + ju) = v;
        bar_sync();
        t += 1;
    }
    let mt = state_t.add(h * DH * DH);
    rep128!(i, { *mt.add(i * DH + ju) = col[i]; });
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn rk_dn_rec_vol(conv_out: *const f32, gate: *const f32, beta: *const f32, z: *const f32, ssm_norm: *const f32,
                                              state_t: *mut f32, attn_o: *mut f32, t_n: i32, eps: f32) {
    dn_rec::<true>(conv_out, gate, beta, z, ssm_norm, state_t, attn_o, t_n, eps)
}
#[no_mangle]
pub unsafe extern "ptx-kernel" fn rk_dn_rec_plain(conv_out: *const f32, gate: *const f32, beta: *const f32, z: *const f32, ssm_norm: *const f32,
                                                state_t: *mut f32, attn_o: *mut f32, t_n: i32, eps: f32) {
    dn_rec::<false>(conv_out, gate, beta, z, ssm_norm, state_t, attn_o, t_n, eps)
}
