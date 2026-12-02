//! Rust host prototype for qwen38-engine. Subcommands:
//!   decode   MODEL PROMPT_FILE N CTX [scalar|avx2]   greedy decode through the C++ engine, Rust loop + Rust argmax
//!   depth    MODEL CTX STEPS [scalar|avx2]           depth-bench loop (zero KV, STEPS tokens at the end of CTX)
//!   sampler  [VOCAB]                                 Rust sampler vs src/engine/sampler.cpp on identical logits (no GPU)
//!   tok      MODEL FILE...                           Rust BPE tokenizer vs src/engine/tokenizer.cpp (no GPU)
mod ffi;
mod gguf;
mod sampler;
mod tokenizer;

use std::time::Instant;

fn secs(a: Instant) -> f64 { a.elapsed().as_secs_f64() }

fn ids_json(ids: &[i32]) -> String {
    let mut s = String::from("[");
    for (i, v) in ids.iter().enumerate() { if i > 0 { s.push(','); } s.push_str(&v.to_string()); }
    s.push(']');
    s
}

fn argmax_of(kind: &str) -> fn(&[f32]) -> i32 { if kind == "avx2" { sampler::argmax_fast } else { sampler::argmax_scalar } }

fn cmd_decode(a: &[String]) -> Result<(), String> {
    let (model, pf, n, ctx) = (&a[0], &a[1], a[2].parse::<usize>().map_err(|e| e.to_string())?, a[3].parse::<i32>().map_err(|e| e.to_string())?);
    let am = argmax_of(a.get(4).map(String::as_str).unwrap_or("scalar"));
    let prompt = std::fs::read(pf).map_err(|e| e.to_string())?;
    let t_load = Instant::now();
    let mut eng = ffi::Engine::open(model, ctx)?;
    let load_s = secs(t_load);
    let prompt_ids = eng.encode(&prompt, true);
    let mut logits = vec![0f32; eng.n_vocab];
    eng.clear();
    let t_pre = Instant::now();
    eng.forward(&prompt_ids, 0, &mut logits)?;
    let prefill_s = secs(t_pre);
    let mut pos = prompt_ids.len() as i32;
    let mut out: Vec<i32> = Vec::with_capacity(n);   // no allocation in the token loop
    let mut cur = am(&logits);
    let t_dec = Instant::now();
    loop {
        if cur == eng.eos() || (eng.is_control(cur) && cur != 0) { break; }
        out.push(cur);
        if out.len() >= n { break; }
        if pos + 1 >= ctx { break; }
        eng.forward(std::slice::from_ref(&cur), pos, &mut logits)?;
        pos += 1;
        cur = am(&logits);
    }
    let dec_s = secs(t_dec);
    println!("{{\"mode\":\"rust_decode\",\"ids\":{},\"generated\":{},\"decode_s\":{:.4},\"decode_tok_s\":{:.4},\"prefill_s\":{:.3},\"load_s\":{:.2},\"gpu_layers\":{},\"argmax\":\"{}\"}}",
             ids_json(&out), out.len(), dec_s, out.len() as f64 / dec_s, prefill_s, load_s, eng.gpu_layers(), a.get(4).map(String::as_str).unwrap_or("scalar"));
    Ok(())
}

fn cmd_depth(a: &[String]) -> Result<(), String> {
    let model = &a[0];
    let ctx = a[1].parse::<i32>().map_err(|e| e.to_string())?;
    let n = a[2].parse::<i32>().map_err(|e| e.to_string())?;   // -n of the C++ depth bench
    let am = argmax_of(a.get(3).map(String::as_str).unwrap_or("scalar"));
    let t_load = Instant::now();
    let mut eng = ffi::Engine::open(model, ctx)?;
    let load_s = secs(t_load);
    let ids = eng.encode(b"The capital of France is", false);   // default -p of the C++ binary
    let mut logits = vec![0f32; eng.n_vocab];
    eng.clear();
    let mut tok = *ids.last().unwrap_or(&0);
    let p0 = ctx - n;
    eng.forward(std::slice::from_ref(&tok), p0, &mut logits)?;   // warm-up (CUDA graph capture)
    let mut out: Vec<i32> = Vec::with_capacity(n as usize);
    let t0 = Instant::now();
    for i in 1..n {
        tok = am(&logits);
        out.push(tok);
        eng.forward(std::slice::from_ref(&tok), p0 + i, &mut logits)?;
    }
    let dt = secs(t0);
    println!("{{\"mode\":\"rust_depth\",\"depth_bench\":{},\"steps\":{},\"decode_tok_s\":{:.4},\"load_s\":{:.2},\"gpu_layers\":{},\"depth_ids\":{}}}",
             ctx, n - 1, (n - 1) as f64 / dt, load_s, eng.gpu_layers(), ids_json(&out));
    Ok(())
}

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; self.0 }
    fn f(&mut self) -> f32 { ((self.next() >> 40) as f32 / 16777216.0 - 0.5) * 24.0 }   // logits in [-12, 12)
}

fn median(v: &mut Vec<f64>) -> f64 { v.sort_by(|a, b| a.partial_cmp(b).unwrap()); v[v.len() / 2] }

fn cmd_sampler(a: &[String]) -> Result<(), String> {
    let vocab = a.first().map(|s| s.parse::<usize>().unwrap()).unwrap_or(248320);
    let draws = 400usize;
    let configs: Vec<(&str, sampler::Params)> = vec![
        ("greedy", sampler::Params::default()),
        ("temp0.7_topk40_topp0.95", sampler::Params { temperature: 0.7, top_k: 40, top_p: 0.95, ..Default::default() }),
        ("temp1.0_minp0.05", sampler::Params { temperature: 1.0, min_p: 0.05, ..Default::default() }),
        ("temp0.6_topk20_rep1.1_pres0.5", sampler::Params { temperature: 0.6, top_k: 20, repeat_penalty: 1.1, presence_penalty: 0.5, repeat_last_n: 64, ..Default::default() }),
        ("greedy_rep1.15", sampler::Params { repeat_penalty: 1.15, repeat_last_n: 128, ..Default::default() }),
    ];
    let mut rng = Lcg(0x1234_5678_9abc_def1);
    let mut base = vec![0f32; vocab];
    for x in base.iter_mut() { *x = rng.f(); }
    let hist: Vec<i32> = (0..200).map(|_| (rng.next() % vocab as u64) as i32).collect();
    let mut all_ok = true;
    println!("{:<34} {:>10} {:>12} {:>12} {:>12}  ids", "config", "draws", "cpp us/draw", "rust us/draw", "rust+avx2");
    for (name, p) in configs {
        // Each draw uses a fresh logits copy (the sampler writes penalties into it) with a few spikes so ties and tops vary.
        let mut cs = ffi::CppSampler::new(vocab);
        let mut rs = sampler::Sampler::new(vocab);
        let mut rs2 = sampler::Sampler::new(vocab);
        cs.reset(&p, &hist);
        rs.reset(&p, &hist);
        rs2.reset(&p, &hist);
        let mut a_ids = Vec::new(); let mut b_ids = Vec::new(); let mut c_ids = Vec::new();
        let (mut ta, mut tb, mut tc) = (0f64, 0f64, 0f64);
        let mut l1 = vec![0f32; vocab]; let mut l2 = vec![0f32; vocab]; let mut l3 = vec![0f32; vocab];
        for d in 0..draws {
            l1.copy_from_slice(&base);
            for _ in 0..8 { let k = (rng.next() % vocab as u64) as usize; l1[k] += (rng.f() + 12.0) * 0.5; }
            if d % 50 == 0 { let k = (rng.next() % vocab as u64) as usize; let k2 = (rng.next() % vocab as u64) as usize; l1[k] = 20.0; l1[k2] = 20.0; }   // exact tie
            l2.copy_from_slice(&l1); l3.copy_from_slice(&l1);
            let t = Instant::now(); let x = cs.sample(&mut l1); ta += secs(t);
            let t = Instant::now(); let y = rs.sample(&mut l2, false); tb += secs(t);
            let t = Instant::now(); let z = rs2.sample(&mut l3, true); tc += secs(t);
            cs.accept(x); rs.accept(y); rs2.accept(z);
            a_ids.push(x); b_ids.push(y); c_ids.push(z);
        }
        let ok = a_ids == b_ids && a_ids == c_ids;
        all_ok &= ok;
        println!("{:<34} {:>10} {:>12.1} {:>12.1} {:>12.1}  {}", name, draws, ta / draws as f64 * 1e6, tb / draws as f64 * 1e6, tc / draws as f64 * 1e6, if ok { "identical" } else { "MISMATCH" });
    }
    // Greedy argmax kernel alone on one fixed row (the decode-loop cost), 2000 reps, median of 5.
    let mut r_sc = Vec::new(); let mut r_av = Vec::new();
    let mut sink = 0i64;
    for _ in 0..5 {
        let t = Instant::now(); for _ in 0..2000 { sink += sampler::argmax_scalar(std::hint::black_box(&base)) as i64; } r_sc.push(secs(t) / 2000.0 * 1e6);
        let t = Instant::now(); for _ in 0..2000 { sink += sampler::argmax_fast(std::hint::black_box(&base)) as i64; } r_av.push(secs(t) / 2000.0 * 1e6);
    }
    println!("argmax over {} logits: scalar {:.1} us, avx2 {:.1} us (sink {})", vocab, median(&mut r_sc), median(&mut r_av), sink);
    println!("sampler_ids_identical={}", all_ok);
    if all_ok { Ok(()) } else { Err("sampler mismatch".into()) }
}

fn cmd_tok(a: &[String]) -> Result<(), String> {
    let model = &a[0];
    let t = Instant::now();
    let meta = gguf::read_meta(model).map_err(|e| e.to_string())?;
    let rt = tokenizer::Tokenizer::from_meta(&meta)?;
    let rust_init = secs(t);
    let t = Instant::now();
    let ct = ffi::CppTokenizer::open(model)?;
    let cpp_init = secs(t);
    println!("init: cpp {:.3} s, rust {:.3} s (vocab {})", cpp_init, rust_init, rt.n_vocab());
    println!("{:<44} {:>9} {:>8} {:>11} {:>11}  ids", "input", "bytes", "tokens", "cpp ms", "rust ms");
    let mut all_ok = true;
    for f in &a[1..] {
        let mut text = std::fs::read(f).map_err(|e| e.to_string())?;
        if let Ok(lim) = std::env::var("TOK_LIMIT") { text.truncate(lim.parse().unwrap()); }
        for special in [true, false] {
            let (mut tc, mut tr) = (Vec::new(), Vec::new());
            let (mut ic, mut ir) = (Vec::new(), Vec::new());
            for _ in 0..5 {
                let t = Instant::now(); ic = ct.encode(&text, special); tc.push(secs(t) * 1e3);
                let t = Instant::now(); ir = rt.encode(&text, special); tr.push(secs(t) * 1e3);
            }
            let ok = ic == ir;
            all_ok &= ok;
            let label = format!("{}{}", std::path::Path::new(f).file_name().unwrap().to_string_lossy(), if special { " (special)" } else { " (plain)" });
            println!("{:<44} {:>9} {:>8} {:>11.3} {:>11.3}  {}", label, text.len(), ic.len(), median(&mut tc), median(&mut tr), if ok { "identical" } else { "MISMATCH" });
        }
    }
    println!("tokenizer_ids_identical={}", all_ok);
    if all_ok { Ok(()) } else { Err("tokenizer mismatch".into()) }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let r = match args.first().map(String::as_str) {
        Some("decode") if args.len() >= 5 => cmd_decode(&args[1..]),
        Some("depth") if args.len() >= 4 => cmd_depth(&args[1..]),
        Some("sampler") => cmd_sampler(&args[1..]),
        Some("tok") if args.len() >= 3 => cmd_tok(&args[1..]),
        _ => { eprintln!("usage: qwen38-rust-host decode MODEL PROMPT N CTX [scalar|avx2] | depth MODEL CTX STEPS [scalar|avx2] | sampler [VOCAB] | tok MODEL FILE..."); std::process::exit(2) }
    };
    if let Err(e) = r { eprintln!("error: {e}"); std::process::exit(1); }
}
