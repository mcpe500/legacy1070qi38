//! Port of src/engine/tokenizer.cpp (qwen35 byte-level BPE, hand-matched pre-tokenizer, same approximate Unicode classes).
use crate::gguf::Meta;
use std::collections::HashMap;

const C_L: u8 = 1;
const C_M: u8 = 2;
const C_N: u8 = 4;
const C_S: u8 = 8;

fn classify(cp: u32) -> u8 {
    if cp < 0x80 {
        if (b'A' as u32..=b'Z' as u32).contains(&cp) || (b'a' as u32..=b'z' as u32).contains(&cp) { return C_L; }
        if (b'0' as u32..=b'9' as u32).contains(&cp) { return C_N; }
        if cp == b' ' as u32 || (0x09..=0x0D).contains(&cp) { return C_S; }
        return 0;
    }
    if cp < 0x100 {
        if cp == 0x85 || cp == 0xA0 { return C_S; }
        if cp == 0xAA || cp == 0xB5 || cp == 0xBA || (cp >= 0xC0 && cp != 0xD7 && cp != 0xF7) { return C_L; }
        if cp == 0xB2 || cp == 0xB3 || cp == 0xB9 || (0xBC..=0xBE).contains(&cp) { return C_N; }
        return 0;
    }
    let r = |a: u32, b: u32| cp >= a && cp <= b;
    if r(0x300, 0x36F) { return C_M; }
    if r(0x483, 0x489) { return C_M; }
    if r(0x591, 0x5C7) { return C_M; }
    if r(0x610, 0x61A) || r(0x64B, 0x65F) || cp == 0x670 { return C_M; }
    if r(0x660, 0x669) || r(0x6F0, 0x6F9) || r(0x966, 0x96F) { return C_N; }
    if r(0x1AB0, 0x1AFF) { return C_M; }
    if r(0x1DC0, 0x1DFF) { return C_M; }
    if r(0x20D0, 0x20FF) { return C_M; }
    if r(0xFE00, 0xFE0F) { return C_M; }
    if r(0xFE20, 0xFE2F) { return C_M; }
    if cp == 0x1680 || r(0x2000, 0x200A) || cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000 { return C_S; }
    if r(0x2150, 0x218F) || r(0x2460, 0x249B) || r(0xFF10, 0xFF19) { return C_N; }
    if r(0x200B, 0x200F) || r(0x2010, 0x2027) || r(0x202A, 0x202E) || r(0x2030, 0x206F) { return 0; }
    if r(0x20A0, 0x20CF) { return 0; }
    if r(0x2100, 0x214F) || r(0x2190, 0x2BFF) { return 0; }
    if r(0x3001, 0x3004) { return 0; }
    if r(0x3008, 0x3020) { return 0; }
    if r(0xFE30, 0xFE6F) || r(0xFF01, 0xFF0F) || r(0xFF1A, 0xFF20) || r(0xFF3B, 0xFF40) || r(0xFF5B, 0xFF65) { return 0; }
    if r(0xE000, 0xF8FF) || r(0xD800, 0xDFFF) { return 0; }
    if r(0x1F000, 0x1FAFF) { return 0; }
    C_L
}

/// Decodes one code point at s[i] (invalid bytes decode as the byte value); advances i.
fn next_cp(s: &[u8], i: &mut usize) -> u32 {
    let c = s[*i];
    let cont = |k: usize, i: usize| i + k < s.len() && (s[i + k] & 0xC0) == 0x80;
    let b = *i;
    if c < 0x80 { *i += 1; return c as u32; }
    if (0xC2..0xE0).contains(&c) && cont(1, b) {
        *i += 2;
        return (((c & 0x1F) as u32) << 6) | (s[b + 1] & 0x3F) as u32;
    }
    if (0xE0..0xF0).contains(&c) && cont(1, b) && cont(2, b) {
        *i += 3;
        return (((c & 0x0F) as u32) << 12) | (((s[b + 1] & 0x3F) as u32) << 6) | (s[b + 2] & 0x3F) as u32;
    }
    if (0xF0..0xF5).contains(&c) && cont(1, b) && cont(2, b) && cont(3, b) {
        *i += 4;
        return (((c & 0x07) as u32) << 18) | (((s[b + 1] & 0x3F) as u32) << 12) | (((s[b + 2] & 0x3F) as u32) << 6) | (s[b + 3] & 0x3F) as u32;
    }
    *i += 1;
    c as u32
}

fn cp_to_utf8(cp: u32, out: &mut Vec<u8>) {
    if cp < 0x80 { out.push(cp as u8); }
    else if cp < 0x800 { out.push(0xC0 | (cp >> 6) as u8); out.push(0x80 | (cp & 0x3F) as u8); }
    else if cp < 0x10000 { out.push(0xE0 | (cp >> 12) as u8); out.push(0x80 | ((cp >> 6) & 0x3F) as u8); out.push(0x80 | (cp & 0x3F) as u8); }
    else { out.push(0xF0 | (cp >> 18) as u8); out.push(0x80 | ((cp >> 12) & 0x3F) as u8); out.push(0x80 | ((cp >> 6) & 0x3F) as u8); out.push(0x80 | (cp & 0x3F) as u8); }
}

struct Cp { cp: u32, b: usize, cls: u8 }

fn pretokenize(text: &[u8], out: &mut Vec<(usize, usize)>) {
    let mut v: Vec<Cp> = Vec::with_capacity(text.len());
    let mut i = 0;
    while i < text.len() { let b = i; let cp = next_cp(text, &mut i); v.push(Cp { cp, b, cls: classify(cp) }); }
    let n = v.len();
    let is_nl = |k: usize| v[k].cp == 13 || v[k].cp == 10;
    let is_lm = |k: usize| k < n && (v[k].cls & (C_L | C_M)) != 0;
    let lower = |k: usize| { let c = v[k].cp; if (65..=90).contains(&c) { c + 32 } else { c } };
    let mut p = 0;
    while p < n {
        let mut end = 0usize;
        if v[p].cp == '\'' as u32 && p + 1 < n {
            let a = lower(p + 1);
            if a == 's' as u32 || a == 't' as u32 || a == 'm' as u32 || a == 'd' as u32 { end = p + 2; }
            else if p + 2 < n {
                let b2 = lower(p + 2);
                let (r, e, v_, l) = ('r' as u32, 'e' as u32, 'v' as u32, 'l' as u32);
                if (a == r && b2 == e) || (a == v_ && b2 == e) || (a == l && b2 == l) { end = p + 3; }
            }
        }
        if end == 0 {
            let mut q = p;
            let prefix_ok = !is_nl(p) && (v[p].cls & (C_L | C_N)) == 0;
            if prefix_ok && p + 1 < n && is_lm(p + 1) { q = p + 1; }
            if is_lm(q) { while q < n && is_lm(q) { q += 1; } end = q; }
        }
        if end == 0 && (v[p].cls & C_N) != 0 { end = p + 1; }
        if end == 0 {
            let punct = |k: usize| (v[k].cls & (C_S | C_L | C_M | C_N)) == 0;
            let mut q = p;
            if v[p].cp == ' ' as u32 && p + 1 < n && punct(p + 1) { q = p + 1; }
            if punct(q) {
                while q < n && punct(q) { q += 1; }
                while q < n && is_nl(q) { q += 1; }
                end = q;
            }
        }
        if end == 0 && (v[p].cls & C_S) != 0 {
            let mut e = p;
            while e < n && (v[e].cls & C_S) != 0 { e += 1; }
            let mut last_nl = n;
            for k in p..e { if is_nl(k) { last_nl = k; } }
            if last_nl != n { end = last_nl + 1; }
            else if e == n { end = e; }
            else if e - p >= 2 { end = e - 1; }
            else { end = e; }
        }
        if end == 0 { end = p + 1; }
        out.push((v[p].b, if end < n { v[end].b } else { text.len() }));
        p = end;
    }
}

pub struct Tokenizer {
    tokens: Vec<Vec<u8>>,
    types: Vec<i32>,
    tok2id: HashMap<Vec<u8>, i32>,
    rank: HashMap<Vec<u8>, i32>,
    specials: Vec<(Vec<u8>, i32)>,
    b2u: [u32; 256],
    pub eos_id: i32,
    pub bos_id: i32,
    pub add_bos: bool,
}

impl Tokenizer {
    pub fn from_meta(m: &Meta) -> Result<Tokenizer, String> {
        if m.strs.get("tokenizer.ggml.model").map(String::as_str) != Some("gpt2") { return Err("tokenizer: model is not gpt2".into()); }
        if m.strs.get("tokenizer.ggml.pre").map(String::as_str) != Some("qwen35") { return Err("tokenizer: pre is not qwen35".into()); }
        if m.tokens.is_empty() || m.token_types.len() != m.tokens.len() { return Err("tokenizer: bad vocab".into()); }
        let mut tok2id = HashMap::with_capacity(m.tokens.len() * 2);
        for (i, t) in m.tokens.iter().enumerate() { tok2id.entry(t.clone()).or_insert(i as i32); }
        let mut rank = HashMap::with_capacity(m.merges.len() * 2);
        for (i, t) in m.merges.iter().enumerate() { rank.entry(t.clone()).or_insert(i as i32); }
        let mut specials: Vec<(Vec<u8>, i32)> = Vec::new();
        for (i, t) in m.tokens.iter().enumerate() { if m.token_types[i] == 3 || m.token_types[i] == 4 { specials.push((t.clone(), i as i32)); } }
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()));   // stable, like std::sort on distinct lengths of equal keys is not guaranteed; ties are rare
        let mut b2u = [0u32; 256];
        let mut n = 0;
        for b in 0..256usize {
            let direct = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
            b2u[b] = if direct { b as u32 } else { let v = 256 + n; n += 1; v };
        }
        let get = |k: &str, d: i64| m.uints.get(k).map(|v| *v as i64).unwrap_or(d);
        Ok(Tokenizer { tokens: m.tokens.clone(), types: m.token_types.clone(), tok2id, rank, specials, b2u,
                       eos_id: get("tokenizer.ggml.eos_token_id", -1) as i32, bos_id: get("tokenizer.ggml.bos_token_id", -1) as i32,
                       add_bos: get("tokenizer.ggml.add_bos_token", 0) != 0 })
    }
    pub fn n_vocab(&self) -> usize { self.tokens.len() }
    pub fn is_control(&self, id: i32) -> bool { id >= 0 && (id as usize) < self.types.len() && self.types[id as usize] == 3 }

    fn bpe_word(&self, utf8: &[u8], out: &mut Vec<i32>) {
        let mut sym: Vec<Vec<u8>> = Vec::with_capacity(utf8.len());
        for &c in utf8 { let mut s = Vec::with_capacity(2); cp_to_utf8(self.b2u[c as usize], &mut s); sym.push(s); }
        let mut key: Vec<u8> = Vec::with_capacity(48);
        while sym.len() > 1 {
            let mut best = i32::MAX;
            let mut at = 0;
            for i in 0..sym.len() - 1 {
                key.clear();
                key.extend_from_slice(&sym[i]);
                key.push(b' ');
                key.extend_from_slice(&sym[i + 1]);
                if let Some(&r) = self.rank.get(&key) { if r < best { best = r; at = i; } }
            }
            if best == i32::MAX { break; }
            let nxt = sym.remove(at + 1);
            sym[at].extend_from_slice(&nxt);
        }
        for s in &sym {
            if let Some(&id) = self.tok2id.get(s) { out.push(id); continue; }
            let mut i = 0;
            while i < s.len() {
                let mut j = i;
                next_cp(s, &mut j);
                if let Some(&id) = self.tok2id.get(&s[i..j]) { out.push(id); }
                i = j;
            }
        }
    }

    fn encode_plain(&self, text: &[u8], out: &mut Vec<i32>) {
        let mut parts = Vec::new();
        pretokenize(text, &mut parts);
        for (a, b) in parts { self.bpe_word(&text[a..b], out); }
    }

    pub fn encode(&self, text: &[u8], parse_special: bool) -> Vec<i32> {
        let mut out = Vec::new();
        if self.add_bos && self.bos_id >= 0 { out.push(self.bos_id); }
        if !parse_special { self.encode_plain(text, &mut out); return out; }
        let (mut pos, mut seg) = (0usize, 0usize);
        while pos < text.len() {
            let mut hit = false;
            for (s, id) in &self.specials {
                if !s.is_empty() && text[pos..].starts_with(s) {
                    if pos > seg { self.encode_plain(&text[seg..pos], &mut out); }
                    out.push(*id);
                    pos += s.len();
                    seg = pos;
                    hit = true;
                    break;
                }
            }
            if !hit { pos += 1; }
        }
        if seg < text.len() { self.encode_plain(&text[seg..], &mut out); }
        out
    }
}
