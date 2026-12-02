# build.sh helper: derive the rust-cuda intr.rs / gemv.rs from the NVPTX-route sources.
import sys
src, dst = sys.argv[1], sys.argv[2]
t = open(src + "/intr.rs").read()
old = '#[inline(always)] pub unsafe fn smem_base() -> u32 { let r: u32; asm!("mov.u32 {r}, rk_smem;", r = out(reg32) r, options(pure, nomem, nostack)); r }'
assert old in t
t = t.replace(old, '''#[inline(always)] pub unsafe fn smem_base() -> u32 {
    let p = cuda_std::shared::dynamic_shared_mem::<u8>() as u64;
    let r: u32; asm!("{{.reg .u64 s; cvta.to.shared.u64 s, {p}; cvt.u32.u64 {r}, s;}}", r = out(reg32) r, p = in(reg64) p, options(pure, nomem, nostack)); r
}''')
open(dst + "/intr.rs", "w").write(t)
g = open(src + "/gemv.rs").read()
g = g.replace('#[no_mangle]\npub unsafe extern "ptx-kernel" fn', '#[cuda_std::kernel]\n#[allow(improper_ctypes_definitions)]\npub unsafe fn')
open(dst + "/gemv.rs", "w").write(g)
