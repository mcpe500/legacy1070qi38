#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]
use core::arch::asm;

#[inline(always)]
unsafe fn dp4a(a: i32, b: i32, c: i32) -> i32 {
    let r: i32;
    asm!("dp4a.s32.s32 {r}, {a}, {b}, {c};", r = out(reg32) r, a = in(reg32) a, b = in(reg32) b, c = in(reg32) c);
    r
}

// One row per warp: int8 dot of w[row] (packed 4 x i8 per i32) with x, FP32 scale, warp-reduced through shfl-free shared-memory-free atomic add.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn gemv_row(w: *const i32, x: *const i32, scale: *const f32, y: *mut f32, k4: i32) {
    let tid: i32; let bid: i32; let bd: i32;
    asm!("mov.u32 {t}, %tid.x;", t = out(reg32) tid);
    asm!("mov.u32 {t}, %ctaid.x;", t = out(reg32) bid);
    asm!("mov.u32 {t}, %ntid.x;", t = out(reg32) bd);
    let mut acc = 0i32;
    let row = w.add((bid * k4) as usize);
    let mut i = tid;
    while i < k4 {
        acc = dp4a(*row.add(i as usize), *x.add(i as usize), acc);
        i += bd;
    }
    let f = acc as f32 * *scale.add(bid as usize);
    // block-wide reduction via atomic add (inner-loop comparison only)
    let _ = atomic_add(y.add(bid as usize), f);
}
#[inline(always)]
unsafe fn atomic_add(p: *mut f32, v: f32) -> f32 {
    let r: f32;
    asm!("atom.global.add.f32 {r}, [{p}], {v};", r = out(reg32) r, p = in(reg64) p, v = in(reg32) v);
    r
}
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! { loop {} }
