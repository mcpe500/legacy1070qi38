#!/usr/bin/env bash
# E47 end-to-end at ~102K context (Bonsai 2.5 27B, GTX 1070 Ti): PLD speculation (T = 2..5 verify batches) with the QRES
# multi-row verify kernel, from the saved 101,957-token state of E45. Runs ONLY in the isolated copy ~/kiro-tmp/exp45 (build_exp/),
# never touches the production tree. Nothing here changes a gate or a default.
#
# Order (each step writes <out>/<tag>.txt|.err; the summary is <out>/SUMMARY.md):
#   0 preflight   GPU must be free (waits up to WAIT_MIN minutes, polling nvidia-smi), no llama-server, files present
#   1 mr_test     kernel gate: multi-row partials == per-row QRES partials byte for byte (n up to 102400, T 2..5) + per-layer timing
#                 (a mismatch stops the script: the lossless claim of step 4 would not hold)
#   2 base        production binary (bb09b16) - greedy reference ids, 256 tokens
#   3 e46         E46 package at T = 1 (fusion + rotation v2 + QRES), no PLD: ids must equal 2
#   4 pld_*       PLD only (no MTP head: QWEN_PLD_ROLL=1, --tmax 256 frees the VRAM for the rollback buffers, --verify-t 5),
#                 pld-max 1 / 2 / 4, verify rows through  a) FP32 per-row  b) QRES per-row  c) QRES multi-row (QWEN_ATTN_MR=1).
#                 Speculative decoding is lossless by construction (verify rows sum like the T = 1 rows), so
#                 a) must equal 2 and b), c) must equal 3. tok/s, PLD hits, acceptance from the engine JSON line.
#   5 kld         teacher-forced KLD at 102K (fp32 ref, fp32 40-slice noise floor, qres), 128 steps on the ids of 2
# Every run checks that all 64 layers are on the GPU (the state file is only valid for gpu_layers 64).
# Usage: bench/e47/run_pld_verify_102k.sh            env: WAIT_MIN (default 0 = fail at once if busy), N (tokens, 256), OUT
set -u
EXP="$HOME/kiro-tmp/exp45/qwen38-engine"
BIN="$EXP/build_exp/qwen38-engine"
PROD="$EXP/build_exp/qwen38-engine.prod_bb09b16"
MRT="$EXP/build_exp/mr_test"
KLD="$EXP/build_exp/kld102k"
MODEL="$HOME/models/27b-bonsai-2.5/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf"
ST="$HOME/kiro-tmp/attn_e2e"
STATE="$ST/prefix.state"; CONT="$ST/cont.txt"
N="${N:-256}"
OUT="${OUT:-$EXP/bench/e47/results_$(date +%Y%m%d_%H%M)}"
mkdir -p "$OUT"
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$OUT/run.log"; }

gpu_busy() { [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ] || pgrep -x llama-server > /dev/null; }
wait_gpu() {
  local waited=0
  while gpu_busy; do
    if [ "$waited" -ge "${WAIT_MIN:-0}" ]; then
      log "GPU busy: $(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader | tr '\n' ';') - stopping (set WAIT_MIN to wait)"
      exit 3
    fi
    sleep 60; waited=$((waited + 1))
  done
}

# ---- 0 preflight
for f in "$BIN" "$PROD" "$MRT" "$KLD" "$MODEL" "$STATE" "$CONT"; do [ -e "$f" ] || { log "missing $f"; exit 2; }; done
wait_gpu
log "preflight ok: GPU free, out $OUT"

run() {   # run TAG "ENV=.. ENV=.." BINARY args...
  local tag="$1" envs="$2" bin="$3"; shift 3
  wait_gpu
  log "run $tag ($envs)"
  env $envs taskset -c 0-3 "$bin" -m "$MODEL" --gpu-layers auto --ctx 102400 --parse-special --state-load "$STATE" -f "$CONT" \
      -n "$N" --temp 0 --seed 42 --gen-mtp-steps 0 "$@" > "$OUT/$tag.txt" 2> "$OUT/$tag.err"
  local rc=$?
  if ! grep -q "GPU: layers 0..63" "$OUT/$tag.err"; then log "  $tag: NOT all 64 layers on the GPU (rc $rc): $(grep -E '^GPU:|error' "$OUT/$tag.err" | head -2 | tr '\n' ' ')"; fi
  log "  $tag rc=$rc"
}

# ---- 1 kernel gate
wait_gpu
log "mr_test"
taskset -c 0-3 "$MRT" 20 > "$OUT/mr_test.txt" 2>&1
MRRC=$?
cat "$OUT/mr_test.txt" | tee -a "$OUT/run.log"
if [ "$MRRC" != 0 ]; then log "mr_test FAILED (rc $MRRC): multi-row verify is not bit-identical, stopping"; exit 4; fi

# ---- 2 / 3 references
run base "QWEN_NONE=1" "$PROD"
E46="QWEN_FUSE_NORM=1 QWEN_ROT_V2=1 QWEN_ATTN_I8=1"
run e46 "$E46" "$BIN"

# ---- 4 PLD verify
PLDA=(--pld 1 --tmax 256 --verify-t 5)
for k in 1 2 4; do
  run "pld${k}_fp32"    "QWEN_FUSE_NORM=1 QWEN_ROT_V2=1 QWEN_PLD_ROLL=1" "$BIN" "${PLDA[@]}" --pld-max "$k"
  run "pld${k}_qres"    "$E46 QWEN_PLD_ROLL=1" "$BIN" "${PLDA[@]}" --pld-max "$k"
  run "pld${k}_qres_mr" "$E46 QWEN_PLD_ROLL=1 QWEN_ATTN_MR=1" "$BIN" "${PLDA[@]}" --pld-max "$k"
done

# ---- 5 KLD (T = 1 teacher forcing; the verify path is checked by exact token match above)
wait_gpu
log "kld102k"
QWEN_FUSE_NORM=1 QWEN_ROT_V2=1 taskset -c 0-3 "$KLD" -m "$MODEL" --state "$STATE" --cont "$CONT" --ref "$OUT/base.txt" --steps 128 \
    --modes fp32,fp32:40,qres > "$OUT/kld.txt" 2> "$OUT/kld.err"
log "  kld rc=$?"

# ---- summary
python3 - "$OUT" <<'PY'
import json, os, sys
out = sys.argv[1]
def last(tag):
    p = os.path.join(out, tag + ".txt")
    if not os.path.exists(p): return None
    L = [l for l in open(p) if l.startswith('{"prompt_tokens"')]
    return json.loads(L[-1]) if L else None
base, e46 = last("base"), last("e46")
rows = []
def cmp(a, b):
    if not a or not b: return "n/a"
    x, y = a["ids"], b["ids"]
    if x == y: return "identical %d/%d" % (len(x), len(y))
    d = next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y)))
    return "DIFFER at %d" % d
tags = ["base", "e46"] + ["pld%d_%s" % (k, v) for k in (1, 2, 4) for v in ("fp32", "qres", "qres_mr")]
lines = ["# E47 PLD + multi-row verify at ~102K (Bonsai 2.5 27B, GTX 1070 Ti)", "",
         "| run | tok/s | ms/token | ids vs base | ids vs e46 | cycles | PLD hits / candidates | drafts accepted | accept hist |",
         "|---|---:|---:|---|---|---:|---|---|---|"]
for t in tags:
    d = last(t)
    if not d: lines.append("| %s | missing | | | | | | | |" % t); continue
    tps = d.get("decode_tok_s", 0)
    lines.append("| %s | %.3f | %.2f | %s | %s | %s | %s / %s | %s / %s | %s |" % (t, tps, 1000.0 / tps if tps else 0, cmp(d, base), cmp(d, e46),
                 d.get("cycles"), d.get("pld_hits"), d.get("pld_candidates"), d.get("draft_n_accepted"), d.get("draft_n"), d.get("accept_hist", [])[:6]))
lines += ["", "Expected (lossless speculation): pld*_fp32 identical to base; e46, pld*_qres, pld*_qres_mr identical to e46.", ""]
for f in ("mr_test.txt", "kld.txt"):
    p = os.path.join(out, f)
    if os.path.exists(p): lines += ["## " + f, "```", open(p).read().strip(), "```", ""]
open(os.path.join(out, "SUMMARY.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
PY
log "done: $OUT/SUMMARY.md"
