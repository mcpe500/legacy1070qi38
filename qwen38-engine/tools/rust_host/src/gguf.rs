//! Minimal GGUF metadata reader: only the keys the tokenizer needs.
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read};

#[derive(Default)]
pub struct Meta {
    pub strs: HashMap<String, String>,
    pub uints: HashMap<String, u64>,
    pub tokens: Vec<Vec<u8>>,
    pub token_types: Vec<i32>,
    pub merges: Vec<Vec<u8>>,
}

struct R<T: Read>(T);
impl<T: Read> R<T> {
    fn u8(&mut self) -> std::io::Result<u8> { let mut b = [0u8; 1]; self.0.read_exact(&mut b)?; Ok(b[0]) }
    fn u32(&mut self) -> std::io::Result<u32> { let mut b = [0u8; 4]; self.0.read_exact(&mut b)?; Ok(u32::from_le_bytes(b)) }
    fn u64(&mut self) -> std::io::Result<u64> { let mut b = [0u8; 8]; self.0.read_exact(&mut b)?; Ok(u64::from_le_bytes(b)) }
    fn bytes(&mut self, n: usize) -> std::io::Result<Vec<u8>> { let mut v = vec![0u8; n]; self.0.read_exact(&mut v)?; Ok(v) }
    fn string(&mut self) -> std::io::Result<Vec<u8>> { let n = self.u64()? as usize; self.bytes(n) }
    fn skip(&mut self, n: usize) -> std::io::Result<()> { self.bytes(n).map(|_| ()) }
}

fn scalar_size(t: u32) -> usize { match t { 0 | 1 | 7 => 1, 2 | 3 => 2, 4..=6 => 4, 10..=12 => 8, _ => 0 } }

fn scalar<T: Read>(r: &mut R<T>, t: u32) -> std::io::Result<u64> {
    Ok(match t {
        0 | 1 | 7 => r.u8()? as u64,
        2 | 3 => { let b = r.bytes(2)?; u16::from_le_bytes([b[0], b[1]]) as u64 }
        4 | 5 | 6 => r.u32()? as u64,
        _ => r.u64()?,
    })
}

pub fn read_meta(path: &str) -> std::io::Result<Meta> {
    let mut r = R(BufReader::with_capacity(1 << 20, File::open(path)?));
    if r.bytes(4)? != b"GGUF" { return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "not a GGUF file")); }
    let _version = r.u32()?;
    let _n_tensors = r.u64()?;
    let n_kv = r.u64()?;
    let mut m = Meta::default();
    for _ in 0..n_kv {
        let key = String::from_utf8_lossy(&r.string()?).into_owned();
        let t = r.u32()?;
        match t {
            8 => { let s = r.string()?; m.strs.insert(key, String::from_utf8_lossy(&s).into_owned()); }
            9 => {
                let et = r.u32()?;
                let n = r.u64()? as usize;
                if et == 8 {
                    let want = key == "tokenizer.ggml.tokens" || key == "tokenizer.ggml.merges";
                    let mut v = Vec::with_capacity(if want { n } else { 0 });
                    for _ in 0..n { let s = r.string()?; if want { v.push(s); } }
                    if key == "tokenizer.ggml.tokens" { m.tokens = v; } else if key == "tokenizer.ggml.merges" { m.merges = v; }
                } else if key == "tokenizer.ggml.token_type" && (et == 4 || et == 5) {
                    let mut v = Vec::with_capacity(n);
                    for _ in 0..n { v.push(r.u32()? as i32); }
                    m.token_types = v;
                } else {
                    let sz = scalar_size(et);
                    if sz == 0 { return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "unsupported array type")); }
                    r.skip(sz * n)?;
                }
            }
            _ => {
                let sz = scalar_size(t);
                if sz == 0 { return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "unsupported value type")); }
                let v = scalar(&mut r, t)?;
                m.uints.insert(key, v);
            }
        }
    }
    Ok(m)
}
