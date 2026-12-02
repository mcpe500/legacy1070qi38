//! Safe-ish wrapper over the C ABI in shim/shim.cpp.
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};

extern "C" {
    fn qr_last_error() -> *const c_char;
    fn qr_open(model: *const c_char, ctx: c_int) -> *mut c_void;
    fn qr_close(h: *mut c_void);
    fn qr_n_vocab(h: *mut c_void) -> c_int;
    fn qr_eos(h: *mut c_void) -> c_int;
    fn qr_is_control(h: *mut c_void, id: i32) -> c_int;
    fn qr_gpu_layers(h: *mut c_void) -> c_int;
    fn qr_encode(h: *mut c_void, text: *const c_char, len: usize, special: c_int, out: *mut i32, cap: c_int) -> c_int;
    fn qr_tok_open(model: *const c_char) -> *mut c_void;
    fn qr_tok_close(h: *mut c_void);
    fn qr_tok_encode(h: *mut c_void, text: *const c_char, len: usize, special: c_int, out: *mut i32, cap: c_int) -> c_int;
    fn qr_clear(h: *mut c_void);
    fn qr_forward(h: *mut c_void, toks: *const i32, t: c_int, pos: c_int, logits: *mut f32) -> c_int;
    fn qr_sampler_new(n_vocab: i64) -> *mut c_void;
    fn qr_sampler_free(s: *mut c_void);
    fn qr_sampler_reset(s: *mut c_void, temp: f32, top_k: c_int, top_p: f32, min_p: f32, rep: f32, pres: f32, last_n: c_int, seed: i64, hist: *const i32, n: usize);
    fn qr_sampler_accept(s: *mut c_void, t: i32);
    fn qr_sampler_sample(s: *mut c_void, logits: *mut f32) -> i32;
}

fn last_error() -> String { unsafe { CStr::from_ptr(qr_last_error()).to_string_lossy().into_owned() } }

pub struct Engine { h: *mut c_void, pub n_vocab: usize }

impl Engine {
    pub fn open(model: &str, ctx: i32) -> Result<Engine, String> {
        let m = CString::new(model).map_err(|e| e.to_string())?;
        let h = unsafe { qr_open(m.as_ptr(), ctx) };
        if h.is_null() { return Err(last_error()); }
        let n_vocab = unsafe { qr_n_vocab(h) } as usize;
        Ok(Engine { h, n_vocab })
    }
    pub fn eos(&self) -> i32 { unsafe { qr_eos(self.h) } }
    pub fn is_control(&self, id: i32) -> bool { unsafe { qr_is_control(self.h, id) != 0 } }
    pub fn gpu_layers(&self) -> i32 { unsafe { qr_gpu_layers(self.h) } }
    pub fn clear(&mut self) { unsafe { qr_clear(self.h) } }
    /// Reference C++ tokenizer.
    pub fn encode(&self, text: &[u8], special: bool) -> Vec<i32> {
        let mut out = vec![0i32; text.len() + 16];
        let n = unsafe { qr_encode(self.h, text.as_ptr() as *const c_char, text.len(), special as c_int, out.as_mut_ptr(), out.len() as c_int) };
        assert!(n >= 0 && (n as usize) <= out.len(), "encode failed: {}", last_error());
        out.truncate(n as usize);
        out
    }
    /// One engine forward call, exactly the call of the C++ decode loop.
    pub fn forward(&mut self, toks: &[i32], pos: i32, logits: &mut [f32]) -> Result<(), String> {
        let r = unsafe { qr_forward(self.h, toks.as_ptr(), toks.len() as c_int, pos, logits.as_mut_ptr()) };
        if r != 0 { Err(last_error()) } else { Ok(()) }
    }
}
impl Drop for Engine { fn drop(&mut self) { unsafe { qr_close(self.h) } } }

/// Reference C++ sampler (src/engine/sampler.cpp).
pub struct CppSampler { s: *mut c_void }
impl CppSampler {
    pub fn new(n_vocab: usize) -> Self { CppSampler { s: unsafe { qr_sampler_new(n_vocab as i64) } } }
    #[allow(clippy::too_many_arguments)]
    pub fn reset(&mut self, p: &crate::sampler::Params, hist: &[i32]) {
        unsafe { qr_sampler_reset(self.s, p.temperature, p.top_k, p.top_p, p.min_p, p.repeat_penalty, p.presence_penalty, p.repeat_last_n, p.seed, hist.as_ptr(), hist.len()) }
    }
    pub fn accept(&mut self, t: i32) { unsafe { qr_sampler_accept(self.s, t) } }
    pub fn sample(&mut self, logits: &mut [f32]) -> i32 { unsafe { qr_sampler_sample(self.s, logits.as_mut_ptr()) } }
}
impl Drop for CppSampler { fn drop(&mut self) { unsafe { qr_sampler_free(self.s) } } }

/// Reference C++ tokenizer built from the GGUF only (no engine, no GPU).
pub struct CppTokenizer { h: *mut c_void }
impl CppTokenizer {
    pub fn open(model: &str) -> Result<Self, String> {
        let m = CString::new(model).map_err(|e| e.to_string())?;
        let h = unsafe { qr_tok_open(m.as_ptr()) };
        if h.is_null() { Err(last_error()) } else { Ok(CppTokenizer { h }) }
    }
    pub fn encode(&self, text: &[u8], special: bool) -> Vec<i32> {
        let mut out = vec![0i32; text.len() + 16];
        let n = unsafe { qr_tok_encode(self.h, text.as_ptr() as *const c_char, text.len(), special as c_int, out.as_mut_ptr(), out.len() as c_int) };
        assert!(n >= 0 && (n as usize) <= out.len(), "encode failed: {}", last_error());
        out.truncate(n as usize);
        out
    }
}
impl Drop for CppTokenizer { fn drop(&mut self) { unsafe { qr_tok_close(self.h) } } }
