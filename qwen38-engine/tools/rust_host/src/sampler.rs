//! Port of src/engine/sampler.cpp (penalties -> top_k -> top_p -> min_p -> temperature -> seeded draw), bit-identical:
//! mt19937_64 and libstdc++'s uniform_real_distribution<double>(0,1) are reproduced, float math uses f32 like the C++.

pub const K_MAX_CAND: usize = 4096;

#[derive(Clone, Copy)]
pub struct Params {
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub presence_penalty: f32,
    pub repeat_last_n: i32,
    pub seed: i64,
}
impl Default for Params {
    fn default() -> Self {
        Params { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, repeat_penalty: 1.0, presence_penalty: 0.0, repeat_last_n: 64, seed: 42 }
    }
}

/// std::mt19937_64
pub struct Mt64 { mt: [u64; 312], idx: usize }
impl Mt64 {
    pub fn new(seed: u64) -> Self {
        let mut mt = [0u64; 312];
        mt[0] = seed;
        for i in 1..312 { mt[i] = 6364136223846793005u64.wrapping_mul(mt[i - 1] ^ (mt[i - 1] >> 62)).wrapping_add(i as u64); }
        Mt64 { mt, idx: 312 }
    }
    fn twist(&mut self) {
        const UM: u64 = 0xFFFF_FFFF_8000_0000;
        const LM: u64 = 0x7FFF_FFFF;
        for i in 0..312 {
            let x = (self.mt[i] & UM) | (self.mt[(i + 1) % 312] & LM);
            let mut xa = x >> 1;
            if x & 1 != 0 { xa ^= 0xB502_6F5A_A966_19E9; }
            self.mt[i] = self.mt[(i + 156) % 312] ^ xa;
        }
        self.idx = 0;
    }
    pub fn next_u64(&mut self) -> u64 {
        if self.idx >= 312 { self.twist(); }
        let mut y = self.mt[self.idx];
        self.idx += 1;
        y ^= (y >> 29) & 0x5555_5555_5555_5555;
        y ^= (y << 17) & 0x71D6_7FFF_EDA6_0000;
        y ^= (y << 37) & 0xFFF7_EEE0_0000_0000;
        y ^= y >> 43;
        y
    }
    /// uniform_real_distribution<double>(0,1): generate_canonical<double,53> takes one 64-bit draw, x / 2^64, clamped below 1.
    pub fn uniform01(&mut self) -> f64 {
        let r = (self.next_u64() as f64) / 18446744073709551616.0;   // exact scaling after the same round-to-nearest as long double -> double
        if r >= 1.0 { f64::from_bits(1.0f64.to_bits() - 1) } else { r }
    }
}

pub struct Sampler {
    p: Params,
    v: usize,
    hist: Vec<i32>,
    idx: Vec<i32>,
    cand_p: Vec<f32>,
    win: Vec<i32>,
    rng: Mt64,
}

/// First index of the maximum (strict `>` scan, like the C++ loops).
pub fn argmax_scalar(v: &[f32]) -> i32 {
    let mut best = 0usize;
    for i in 1..v.len() { if v[i] > v[best] { best = i; } }
    best as i32
}

/// AVX2 argmax with the same first-maximum tie rule (no NaN in logits). Falls back to scalar without AVX2.
pub fn argmax_fast(v: &[f32]) -> i32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") { return unsafe { argmax_avx2(v) }; }
    }
    argmax_scalar(v)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn argmax_avx2(v: &[f32]) -> i32 {
    use std::arch::x86_64::*;
    let n = v.len();
    let p = v.as_ptr();
    let mut i = 0usize;
    let mut m0 = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut m1 = m0;
    while i + 16 <= n {
        m0 = _mm256_max_ps(m0, _mm256_loadu_ps(p.add(i)));
        m1 = _mm256_max_ps(m1, _mm256_loadu_ps(p.add(i + 8)));
        i += 16;
    }
    let m = _mm256_max_ps(m0, m1);
    let mut lanes = [0f32; 8];
    _mm256_storeu_ps(lanes.as_mut_ptr(), m);
    let mut mx = lanes.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    while i < n { if *p.add(i) > mx { mx = *p.add(i); } i += 1; }
    // first index equal to the maximum
    let target = _mm256_set1_ps(mx);
    let mut j = 0usize;
    while j + 8 <= n {
        let mask = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_EQ_OQ>(_mm256_loadu_ps(p.add(j)), target));
        if mask != 0 { return (j + mask.trailing_zeros() as usize) as i32; }
        j += 8;
    }
    while j < n { if *p.add(j) == mx { return j as i32; } j += 1; }
    0
}

impl Sampler {
    pub fn new(n_vocab: usize) -> Self {
        Sampler { p: Params::default(), v: n_vocab, hist: Vec::with_capacity(1 << 14), idx: (0..n_vocab as i32).collect(),
                  cand_p: vec![0.0; K_MAX_CAND], win: Vec::with_capacity(1024), rng: Mt64::new(0) }
    }
    pub fn reset(&mut self, p: &Params, history: &[i32]) {
        self.p = *p;
        self.p.repeat_last_n = self.p.repeat_last_n.clamp(0, 1024);
        self.hist.clear();
        let keep = history.len().min(1024);
        self.hist.extend_from_slice(&history[history.len() - keep..]);
        self.rng = Mt64::new(if p.seed >= 0 { p.seed as u64 } else { 0x9E37_79B9_7F4A_7C15 });
    }
    pub fn accept(&mut self, t: i32) {
        if self.hist.len() >= 4096 { self.hist.drain(0..2048); }
        self.hist.push(t);
    }
    pub fn sample(&mut self, logits: &mut [f32], fast_argmax: bool) -> i32 {
        let p = self.p;
        if p.repeat_last_n > 0 && (p.repeat_penalty != 1.0 || p.presence_penalty != 0.0) && !self.hist.is_empty() {
            let n = self.hist.len().min(p.repeat_last_n as usize);
            self.win.clear();
            self.win.extend_from_slice(&self.hist[self.hist.len() - n..]);
            self.win.sort_unstable();
            self.win.dedup();
            for &t in &self.win {
                if t < 0 || t as usize >= self.v { continue; }
                let l = &mut logits[t as usize];
                if p.repeat_penalty != 1.0 { *l = if *l > 0.0 { *l / p.repeat_penalty } else { *l * p.repeat_penalty }; }
                *l -= p.presence_penalty;
            }
        }
        if p.temperature <= 0.0 {
            return if fast_argmax { argmax_fast(&logits[..self.v]) } else { argmax_scalar(&logits[..self.v]) };
        }
        let kk = (if p.top_k > 0 { p.top_k as usize } else { K_MAX_CAND }).min(K_MAX_CAND).min(self.v);
        let lg: &[f32] = logits;
        let gt = |a: &i32, b: &i32| {
            let (la, lb) = (lg[*a as usize], lg[*b as usize]);
            if la > lb || (la == lb && a < b) { std::cmp::Ordering::Less } else if la == lb && a == b { std::cmp::Ordering::Equal } else { std::cmp::Ordering::Greater }
        };
        if kk < self.v { self.idx.select_nth_unstable_by(kk, gt); }
        self.idx[..kk].sort_unstable_by(gt);
        let mut n = kk;
        let mx = lg[self.idx[0] as usize];
        let mut sum = 0f64;
        for i in 0..n { self.cand_p[i] = (lg[self.idx[i] as usize] - mx).exp(); sum += self.cand_p[i] as f64; }
        for i in 0..n { self.cand_p[i] = (self.cand_p[i] as f64 / sum) as f32; }
        if p.top_p < 1.0 {
            let mut c = 0f64;
            let mut cut = n;
            for i in 0..n {
                c += self.cand_p[i] as f64;
                if c >= p.top_p as f64 { cut = i + 1; break; }
            }
            n = cut.max(1);
        }
        if p.min_p > 0.0 {
            let thr = p.min_p * self.cand_p[0];
            let mut cut = 1;
            while cut < n && self.cand_p[cut] >= thr { cut += 1; }
            n = cut;
        }
        let mut s2 = 0f64;
        for i in 0..n { self.cand_p[i] = ((lg[self.idx[i] as usize] - mx) / p.temperature).exp(); s2 += self.cand_p[i] as f64; }
        let mut r = self.rng.uniform01() * s2;
        for i in 0..n {
            r -= self.cand_p[i] as f64;
            if r <= 0.0 { return self.idx[i]; }
        }
        self.idx[n - 1]
    }
}
