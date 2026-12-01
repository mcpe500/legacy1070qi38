#!/usr/bin/env bash
# Head-to-head C++ vs Rust host driver (tools/rust_host), interleaved, 3 repeats, one GPU job at a time.
# Usage: run_rust.sh [REPEATS]    Output: results/rv_<cfg>_<impl>_r<k>.json (+ .err), summary by bench/max_tps/rust_vs_cpp.py
# Configs: dec4k (128 tokens, LRU prompt, ctx 4096, --mtp-steps 0), d32768 and d102400 (depth bench, -n 32).
# Impls: cpp (build/qwen38-engine), rust_scalar, rust_avx2 (tools/rust_host binary; same engine objects, Rust loop and argmax).
set -u
here="$(cd "$(dirname "$0")" && pwd)"; eng="$(cd "$here/../.." && pwd)"; out="$here/results"
CPP="$eng/build/qwen38-engine"; RS="$eng/tools/rust_host/target/release/qwen38-rust-host"
MODEL="${MODEL:-$HOME/models/27b-bonsai-2.5/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf}"
REPEATS="${1:-3}"
gpu_check() { if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || pgrep -x llama-server >/dev/null; then echo "GPU busy, stop"; exit 3; fi; }
run() { # run NAME cmd...   (stdout -> json, stderr -> err)
  local name="$1"; shift; gpu_check
  printf '%q ' "$@" > "$out/rv_$name.cmd"; echo >> "$out/rv_$name.cmd"
  "$@" > "$out/rv_$name.json" 2> "$out/rv_$name.err"; echo "$name rc=$?"
}
for k in $(seq 1 "$REPEATS"); do
  run dec4k_cpp_r$k env taskset -c 0-3 "$CPP" -m "$MODEL" --gpu-layers auto --temp 0 --seed 42 --ctx 4096 -f /tmp/lru_prompt.txt --parse-special -n 128 --mtp-steps 0
  run dec4k_rust_scalar_r$k taskset -c 0-3 "$RS" decode "$MODEL" /tmp/lru_prompt.txt 128 4096 scalar
  run dec4k_rust_avx2_r$k taskset -c 0-3 "$RS" decode "$MODEL" /tmp/lru_prompt.txt 128 4096 avx2
done
for c in 32768 102400; do
  for k in $(seq 1 "$REPEATS"); do
    run d${c}_cpp_r$k env QWEN_DEPTH_IDS=1 taskset -c 0-3 "$CPP" -m "$MODEL" --gpu-layers auto --temp 0 --seed 42 --ctx $c --depth-bench $c -n 32
    run d${c}_rust_scalar_r$k taskset -c 0-3 "$RS" depth "$MODEL" $c 32 scalar
    run d${c}_rust_avx2_r$k taskset -c 0-3 "$RS" depth "$MODEL" $c 32 avx2
  done
done
