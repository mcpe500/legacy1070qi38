#!/usr/bin/env bash
# Reproduces the 102K-context decode results of the README (Ternary Bonsai 2.5 27B PTQ1_0 on a GTX 1070 Ti 8 GB):
# one ~102K-token ChatML request (a needle + this engine's source listing + a task asking for a long answer), 256 generated
# tokens, temp 0, seed 42, as in spec/AGENTS/KIRO-USAGE.md E45-E48.
#
#   bench/repro/repro_102k.sh            # prefill once into a state file (~31 min), then 3 decode configurations (~1 min each)
#   KLD=1 bench/repro/repro_102k.sh      # + teacher-forced KLD of the int8 attention vs the FP32 noise floor (~1.5 min)
#
# Configurations (same binary, environment switches of src/cuda):
#   fp32_ref   QWEN_FUSE_NORM=0 QWEN_ROT_V2=0   the kernels as before E46 (reference)
#   default    (no env)                          fused residual add + RMSNorm and register FWHT rotation, lossless
#   int8       QWEN_ATTN_I8=1                    + int8-K decode attention (QRES), not bit-identical by design
# Checks: every run must keep all 64 layers on the GPU; ids are compared with each other and with expected_ids_102k.json (the
# tokens of the production binary bb09b16 on the same prompt and model: a matching GPU / driver should reproduce them exactly).
# Output: $WORK/<tag>.txt|.err and $WORK/SUMMARY.md.   Env: MODEL, ENGINE, WORK (default ~/qwen38-repro), N (256), KLD.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
MODEL="${MODEL:-$HOME/models/27b-bonsai-2.5/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf}"
ENGINE="${ENGINE:-$ROOT/build/qwen38-engine}"
WORK="${WORK:-$HOME/qwen38-repro}"
N="${N:-256}"
mkdir -p "$WORK"
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$WORK/run.log"; }
die() { log "ERROR: $*"; exit 2; }

[ -x "$ENGINE" ] || die "engine not built: $ENGINE (see README: cmake + ninja -C build -j4)"
[ -s "$MODEL" ] || die "model missing: $MODEL (scripts/get_models.sh)"
(cd "$HERE" && sha256sum -c --quiet prompt102k.sha256) || die "prompt files changed (prompt102k.sha256)"
if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ] || pgrep -x llama-server > /dev/null; then
  die "the GPU is in use by another process: $(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader | tr '\n' ';')"
fi
COMMON=(-m "$MODEL" --gpu-layers auto --ctx 102400 --parse-special --temp 0 --seed 42 --gen-mtp-steps 0)

# ---- 1. prefill the prefix once and save the state (KV of 16 attention layers + DeltaNet state, ~1.4 GB)
STATE="$WORK/prefix.state"
if [ ! -s "$STATE" ]; then
  log "prefill of the ~102K-token prefix into $STATE (about 31 minutes on a GTX 1070 Ti)"
  taskset -c 0-3 "$ENGINE" "${COMMON[@]}" -f "$HERE/prompt102k_prefix.txt" --state-save "$STATE" > "$WORK/state_save.txt" 2> "$WORK/state_save.err" \
    || die "state-save failed: $(tail -2 "$WORK/state_save.err")"
  grep -q "GPU: layers 0..63" "$WORK/state_save.err" || die "not all 64 layers on the GPU (VRAM in use by something else?)"
  log "  $(tail -1 "$WORK/state_save.txt" | cut -c1-200)"
else
  log "reusing $STATE"
fi

# ---- 2. decode configurations from the state
run() {   # run TAG "ENV=..."
  local tag="$1" envs="$2"
  log "decode $tag ($envs)"
  env $envs taskset -c 0-3 "$ENGINE" "${COMMON[@]}" --state-load "$STATE" -f "$HERE/prompt102k_cont.txt" -n "$N" > "$WORK/$tag.txt" 2> "$WORK/$tag.err" \
    || { log "  $tag FAILED: $(tail -2 "$WORK/$tag.err" | tr '\n' ' ')"; return; }
  grep -q "GPU: layers 0..63" "$WORK/$tag.err" || log "  WARNING $tag: not all 64 layers on the GPU"
}
run fp32_ref "QWEN_FUSE_NORM=0 QWEN_ROT_V2=0"
run default "QWEN_REPRO=1"
run int8 "QWEN_ATTN_I8=1"

# ---- 3. optional teacher-forced KLD (bench/e46/kld102k.cpp, linked against the engine objects of build/)
if [ "${KLD:-0}" = 1 ]; then
  B="$ROOT/build"; D="$B/CMakeFiles/qwen38-engine.dir"
  LB="$(grep -E '^LLAMA_BUILD:' "$B/CMakeCache.txt" | cut -d= -f2)/bin"; LS="$(grep -E '^LLAMA_SRC:' "$B/CMakeCache.txt" | cut -d= -f2)"
  CU="$(dirname "$(dirname "$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)")")/targets/x86_64-linux"
  log "building kld102k"
  c++ -O3 -std=gnu++17 -march=native -I"$ROOT/src/engine" -I"$ROOT/src/cpu" -I"$ROOT/src/packer" -I"$ROOT/src/cuda" -I"$ROOT/third_party" \
      -I"$ROOT/src/common" -I"$LS/ggml/include" -isystem "$CU/include" -c "$ROOT/bench/e46/kld102k.cpp" -o "$WORK/kld102k.o" && \
  c++ -O3 "$WORK/kld102k.o" "$D/src/engine/engine.cpp.o" "$D/src/engine/tokenizer.cpp.o" "$D/src/engine/alloc_guard.cpp.o" "$D/src/engine/sampler.cpp.o" \
      "$D/src/engine/generator.cpp.o" "$D/src/cpu/cpu_ops.cpp.o" -o "$WORK/kld102k" -L"$CU/lib/stubs" -L"$CU/lib" -Wl,-rpath,"$LB:$CU/lib" \
      "$B/libgpu_cuda.a" "$B/libqmat.a" "$B/libgguf_index.a" "$LB/libggml-cpu.so" "$LB/libggml.so" "$LB/libggml-base.so" "$CU/lib/libcudart.so" \
      -lpthread -ldl "$CU/lib/libcublas.so" "$CU/lib/libcublasLt.so" -lrt \
    || die "kld102k build failed"
  log "KLD (128 teacher-forced steps)"
  taskset -c 0-3 "$WORK/kld102k" -m "$MODEL" --state "$STATE" --cont "$HERE/prompt102k_cont.txt" --ref "$WORK/fp32_ref.txt" --steps 128 \
      --modes fp32,fp32:40,qres > "$WORK/kld.txt" 2> "$WORK/kld.err" || log "  kld FAILED: $(tail -2 "$WORK/kld.err" | tr '\n' ' ')"
fi

# ---- 4. summary
python3 - "$WORK" "$HERE/expected_ids_102k.json" <<'PY'
import json, os, sys
work, exp = sys.argv[1], json.load(open(sys.argv[2]))["ids"]
def last(tag):
    p = os.path.join(work, tag + ".txt")
    L = [l for l in open(p)] if os.path.exists(p) else []
    L = [json.loads(l) for l in L if l.startswith('{"prompt_tokens"')]
    return L[-1] if L else None
def cmp(a, b):
    if a == b: return "identical %d/%d" % (len(a), len(b))
    return "differ at token %d" % next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
ref = last("fp32_ref")
lines = ["# 102K reproduction (Ternary Bonsai 2.5 27B PTQ1_0)", "",
         "| config | decode tok/s | ms/token | prefill reused | ids vs fp32_ref | ids vs expected (bb09b16) |", "|---|---:|---:|---:|---|---|"]
for t in ("fp32_ref", "default", "int8"):
    d = last(t)
    if not d: lines.append("| %s | failed | | | | |" % t); continue
    lines.append("| %s | %.3f | %.2f | %d | %s | %s |" % (t, d["decode_tok_s"], 1000.0 / d["decode_tok_s"], d.get("reused_tokens", 0),
                 cmp(d["ids"], ref["ids"]) if ref else "n/a", cmp(d["ids"], exp)))
lines += ["", "Measured on the reference machine (GTX 1070 Ti, driver 580.178.04, CUDA 12.6): fp32_ref 16.04, default 16.44-16.47,",
          "int8 18.19-18.22 tok/s; all three identical to the expected ids (spec/AGENTS/KIRO-USAGE.md E48).", ""]
k = os.path.join(work, "kld.txt")
if os.path.exists(k): lines += ["## KLD", "```", open(k).read().strip(), "```"]
open(os.path.join(work, "SUMMARY.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
PY
log "done: $WORK/SUMMARY.md"
