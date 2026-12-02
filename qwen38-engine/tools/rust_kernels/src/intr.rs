//! PTX intrinsics for sm_61 as inline asm (rustc's core::arch::nvptx has no dp4a / prmt / shfl.sync / cvt.f16).
use core::arch::asm;

#[inline(always)] pub unsafe fn tid_x() -> u32 { let r: u32; asm!("mov.u32 {r}, %tid.x;", r = out(reg32) r, options(pure, nomem, nostack)); r }
#[inline(always)] pub unsafe fn ntid_x() -> u32 { let r: u32; asm!("mov.u32 {r}, %ntid.x;", r = out(reg32) r, options(pure, nomem, nostack)); r }
#[inline(always)] pub unsafe fn ctaid_x() -> u32 { let r: u32; asm!("mov.u32 {r}, %ctaid.x;", r = out(reg32) r, options(pure, nomem, nostack)); r }
#[inline(always)] pub unsafe fn ctaid_y() -> u32 { let r: u32; asm!("mov.u32 {r}, %ctaid.y;", r = out(reg32) r, options(pure, nomem, nostack)); r }
#[inline(always)] pub unsafe fn nctaid_x() -> u32 { let r: u32; asm!("mov.u32 {r}, %nctaid.x;", r = out(reg32) r, options(pure, nomem, nostack)); r }

#[inline(always)] pub unsafe fn bar_sync() { asm!("bar.sync 0;", options(nostack)); }

#[inline(always)] pub unsafe fn dp4a(a: u32, b: u32, c: i32) -> i32 {
    let r: i32; asm!("dp4a.s32.s32 {r}, {a}, {b}, {c};", r = out(reg32) r, a = in(reg32) a, b = in(reg32) b, c = in(reg32) c, options(pure, nomem, nostack)); r
}
#[inline(always)] pub unsafe fn prmt<const SEL: u32>(a: u32, b: u32) -> u32 {
    let r: u32; asm!("prmt.b32 {r}, {a}, {b}, {s};", r = out(reg32) r, a = in(reg32) a, b = in(reg32) b, s = const SEL, options(pure, nomem, nostack)); r
}
/// 3 * x with one shl+add (ptxas folds it into ISCADD, as in the CUDA kernel).
#[inline(always)] pub unsafe fn times3(x: u32) -> u32 {
    let r: u32; asm!("{{.reg .u32 t; shl.b32 t, {x}, 1; add.u32 {r}, t, {x};}}", r = out(reg32) r, x = in(reg32) x, options(pure, nomem, nostack)); r
}
#[inline(always)] pub unsafe fn fma(a: f32, b: f32, c: f32) -> f32 {
    let r: f32; asm!("fma.rn.f32 {r}, {a}, {b}, {c};", r = out(reg32) r, a = in(reg32) a, b = in(reg32) b, c = in(reg32) c, options(pure, nomem, nostack)); r
}
/// fp16 bits (low 16 of h) -> f32 with the hardware conversion (a conversion, not half arithmetic).
#[inline(always)] pub unsafe fn f16_cvt(h: u32) -> f32 {
    let r: f32; asm!("{{.reg .b16 hs; cvt.u16.u32 hs, {h}; cvt.f32.f16 {r}, hs;}}", r = out(reg32) r, h = in(reg32) h, options(pure, nomem, nostack)); r
}
#[inline(always)] pub unsafe fn shfl_xor_u32(v: u32, m: u32) -> u32 {
    let r: u32; asm!("shfl.sync.bfly.b32 {r}, {v}, {m}, 0x1f, 0xffffffff;", r = out(reg32) r, v = in(reg32) v, m = in(reg32) m, options(nomem, nostack)); r
}
#[inline(always)] pub unsafe fn shfl_xor_f32(v: f32, m: u32) -> f32 { f32::from_bits(shfl_xor_u32(v.to_bits(), m)) }
#[inline(always)] pub unsafe fn shfl_idx_u32(v: u32, lane: u32) -> u32 {
    let r: u32; asm!("shfl.sync.idx.b32 {r}, {v}, {m}, 0x1f, 0xffffffff;", r = out(reg32) r, v = in(reg32) v, m = in(reg32) lane, options(nomem, nostack)); r
}

// ld.global.nc (the __ldg path)
#[inline(always)] pub unsafe fn ldg_u32(p: *const u32) -> u32 { let r: u32; asm!("ld.global.nc.u32 {r}, [{p}];", r = out(reg32) r, p = in(reg64) p, options(pure, readonly, nostack)); r }
#[inline(always)] pub unsafe fn ldg_u16(p: *const u16) -> u32 { let r: u32; asm!("{{.reg .u16 h; ld.global.nc.u16 h, [{p}]; cvt.u32.u16 {r}, h;}}", r = out(reg32) r, p = in(reg64) p, options(pure, readonly, nostack)); r }
#[inline(always)] pub unsafe fn ldg_u8(p: *const u8) -> u32 { let r: u32; asm!("{{.reg .u16 h; ld.global.nc.u8 h, [{p}]; cvt.u32.u16 {r}, h;}}", r = out(reg32) r, p = in(reg64) p, options(pure, readonly, nostack)); r }
#[inline(always)] pub unsafe fn ldg_f32(p: *const f32) -> f32 { f32::from_bits(ldg_u32(p as *const u32)) }
#[inline(always)] pub unsafe fn ldg_v4(p: *const u32) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    asm!("ld.global.nc.v4.u32 {{{a},{b},{c},{d}}}, [{p}];", a = out(reg32) a, b = out(reg32) b, c = out(reg32) c, d = out(reg32) d, p = in(reg64) p, options(pure, readonly, nostack));
    [a, b, c, d]
}

// Dynamic shared memory: `rk_smem` is declared by build.sh in the PTX (`.extern .shared .align 16 .b8 rk_smem[];`).
#[inline(always)] pub unsafe fn smem_base() -> u32 { let r: u32; asm!("mov.u32 {r}, rk_smem;", r = out(reg32) r, options(pure, nomem, nostack)); r }
#[inline(always)] pub unsafe fn lds_u32(a: u32) -> u32 { let r: u32; asm!("ld.shared.u32 {r}, [{a}];", r = out(reg32) r, a = in(reg32) a, options(pure, readonly, nostack)); r }
#[inline(always)] pub unsafe fn lds_f32(a: u32) -> f32 { f32::from_bits(lds_u32(a)) }
#[inline(always)] pub unsafe fn lds_v4(a: u32) -> [u32; 4] {
    let (x, y, z, w): (u32, u32, u32, u32);
    asm!("ld.shared.v4.u32 {{{x},{y},{z},{w}}}, [{a}];", x = out(reg32) x, y = out(reg32) y, z = out(reg32) z, w = out(reg32) w, a = in(reg32) a, options(pure, readonly, nostack));
    [x, y, z, w]
}
#[inline(always)] pub unsafe fn sts_u32(a: u32, v: u32) { asm!("st.shared.u32 [{a}], {v};", a = in(reg32) a, v = in(reg32) v, options(nostack)); }
#[inline(always)] pub unsafe fn sts_v4(a: u32, v: [u32; 4]) {
    asm!("st.shared.v4.u32 [{a}], {{{x},{y},{z},{w}}};", a = in(reg32) a, x = in(reg32) v[0], y = in(reg32) v[1], z = in(reg32) v[2], w = in(reg32) v[3], options(nostack));
}

// ---- FP32 ops without the .rn suffix, like nvcc's PTX (-fmad=true): ptxas may contract a single-use mul feeding an add/sub into an FMA,
// exactly as it does for the CUDA kernels. Rust's own f32 ops would emit mul.rn / add.rn, which ptxas never fuses. Bit-identity with the
// CUDA kernels needs the same PTX dataflow, so the attention port writes every op through these.
#[inline(always)] pub unsafe fn fmul(a: f32, b: f32) -> f32 { let r: f32; asm!("mul.f32 {r}, {a}, {b};", r = out(reg32) r, a = in(reg32) a, b = in(reg32) b, options(pure, nomem, nostack)); r }
#[inline(always)] pub unsafe fn fadd(a: f32, b: f32) -> f32 { let r: f32; asm!("add.f32 {r}, {a}, {b};", r = out(reg32) r, a = in(reg32) a, b = in(reg32) b, options(pure, nomem, nostack)); r }
#[inline(always)] pub unsafe fn fsub(a: f32, b: f32) -> f32 { let r: f32; asm!("sub.f32 {r}, {a}, {b};", r = out(reg32) r, a = in(reg32) a, b = in(reg32) b, options(pure, nomem, nostack)); r }
#[inline(always)] pub unsafe fn fmax(a: f32, b: f32) -> f32 { let r: f32; asm!("max.f32 {r}, {a}, {b};", r = out(reg32) r, a = in(reg32) a, b = in(reg32) b, options(pure, nomem, nostack)); r }
#[inline(always)] pub unsafe fn fneg(a: f32) -> f32 { let r: f32; asm!("neg.f32 {r}, {a};", r = out(reg32) r, a = in(reg32) a, options(pure, nomem, nostack)); r }
/// expf as nvcc 12.6 compiles it without fast-math (libdevice __nv_expf): bit-exact copy of the PTX sequence.
#[inline(always)] pub unsafe fn expf(x: f32) -> f32 {
    let r: f32;
    asm!(
        "{{.reg .f32 t, s, f8, y, a, b, e, sc; .reg .b32 bi;",
        "fma.rn.f32 t, {x}, 0f3BBB989D, 0f3F000000;",
        "cvt.sat.f32.f32 s, t;",
        "fma.rm.f32 f8, s, 0f437C0000, 0f4B400001;",
        "add.f32 y, f8, 0fCB40007F;",
        "neg.f32 y, y;",
        "fma.rn.f32 a, {x}, 0f3FB8AA3B, y;",
        "fma.rn.f32 b, {x}, 0f32A57060, a;",
        "mov.b32 bi, f8; shl.b32 bi, bi, 23; mov.b32 sc, bi;",
        "ex2.approx.ftz.f32 e, b;",
        "mul.f32 {r}, e, sc;}}",
        r = out(reg32) r, x = in(reg32) x, options(pure, nomem, nostack));
    r
}
#[inline(always)] pub unsafe fn lds_v2(a: u32) -> [u32; 2] {
    let (x, y): (u32, u32);
    asm!("ld.shared.v2.u32 {{{x},{y}}}, [{a}];", x = out(reg32) x, y = out(reg32) y, a = in(reg32) a, options(pure, readonly, nostack));
    [x, y]
}
#[inline(always)] pub unsafe fn sts_v2(a: u32, v: [u32; 2]) { asm!("st.shared.v2.u32 [{a}], {{{x},{y}}};", a = in(reg32) a, x = in(reg32) v[0], y = in(reg32) v[1], options(nostack)); }
#[inline(always)] pub unsafe fn ld_u32(p: *const u32) -> u32 { let r: u32; asm!("ld.global.u32 {r}, [{p}];", r = out(reg32) r, p = in(reg64) p, options(pure, readonly, nostack)); r }
#[inline(always)] pub unsafe fn idiv(a: i32, b: i32) -> i32 { let r: i32; asm!("div.s32 {r}, {a}, {b};", r = out(reg32) r, a = in(reg32) a, b = in(reg32) b, options(pure, nomem, nostack)); r }
#[inline(always)] pub unsafe fn fsqrt_rn(a: f32) -> f32 { let r: f32; asm!("sqrt.rn.f32 {r}, {a};", r = out(reg32) r, a = in(reg32) a, options(pure, nomem, nostack)); r }
#[inline(always)] pub unsafe fn frcp_rn(a: f32) -> f32 { let r: f32; asm!("rcp.rn.f32 {r}, {a};", r = out(reg32) r, a = in(reg32) a, options(pure, nomem, nostack)); r }
#[inline(always)] pub unsafe fn fdiv_rn(a: f32, b: f32) -> f32 { let r: f32; asm!("div.rn.f32 {r}, {a}, {b};", r = out(reg32) r, a = in(reg32) a, b = in(reg32) b, options(pure, nomem, nostack)); r }
/// shared load that LLVM must not merge with an earlier load of the same address (ld.volatile.shared): keeps register pressure low like the C++ DN_VOL read.
#[inline(always)] pub unsafe fn lds_f32_vol(a: u32) -> f32 { let r: f32; asm!("ld.volatile.shared.f32 {r}, [{a}];", r = out(reg32) r, a = in(reg32) a, options(nostack)); r }
#[inline(always)] pub unsafe fn sts_f32(a: u32, v: f32) { sts_u32(a, v.to_bits()) }
#[inline(always)] pub unsafe fn ld_f32(p: *const f32) -> f32 { f32::from_bits(ld_u32(p as *const u32)) }

/// (ex2.approx(b), scale) of the nvcc expf sequence, for callers where nvcc contracts the final `mul` into a following add (silu: 1 + e).
#[inline(always)] pub unsafe fn expf_parts(x: f32) -> (f32, f32) {
    let (e, sc): (f32, f32);
    asm!(
        "{{.reg .f32 t, s, f8, y, a, b; .reg .b32 bi;",
        "fma.rn.f32 t, {x}, 0f3BBB989D, 0f3F000000;",
        "cvt.sat.f32.f32 s, t;",
        "fma.rm.f32 f8, s, 0f437C0000, 0f4B400001;",
        "add.f32 y, f8, 0fCB40007F;",
        "neg.f32 y, y;",
        "fma.rn.f32 a, {x}, 0f3FB8AA3B, y;",
        "fma.rn.f32 b, {x}, 0f32A57060, a;",
        "mov.b32 bi, f8; shl.b32 bi, bi, 23; mov.b32 {sc}, bi;",
        "ex2.approx.ftz.f32 {e}, b;}}",
        e = out(reg32) e, sc = out(reg32) sc, x = in(reg32) x, options(pure, nomem, nostack));
    (e, sc)
}
