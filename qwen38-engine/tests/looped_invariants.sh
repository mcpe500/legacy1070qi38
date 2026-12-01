#!/usr/bin/env bash
# Tier C of the looped Bonsai 2.5 path: behavioural invariants on the real model (GPU, ~35 min). Results go to
# bench/looped_bonsai25/results/inv_*.txt, the summary to inv_summary.txt. Exit 0 = every check passed.
#   usage: tests/looped_invariants.sh [quick]     (quick = skip the 2K-token NLL mapping experiment)
# Needs: build/ (cmake + ninja -j4), build_base/qwen38-engine (untouched base) only for regenerating base ids,
#        ~/models/27b-bonsai-2.5/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf, ~/models/looped-qwen38 (scripts/get_models.sh looped),
#        the Bonsai MTP head ~/kiro-tmp/bonsai25/b25_head_blk64.gguf (MTP checks are skipped with a note when it is absent).
set -u
cd "$(dirname "$0")/.."
R=bench/looped_bonsai25/results
E=build/qwen38-engine
M="${MODEL:-$HOME/models/27b-bonsai-2.5/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf}"
HEAD="${MTP_HEAD:-$HOME/kiro-tmp/bonsai25/b25_head_blk64.gguf}"
PROMPT="${PROMPT:-/tmp/lru_prompt.txt}"
SUM="$R/inv_summary.txt"
: > "$SUM"
FAILS=0
pass() { echo "PASS $1${2:+ : $2}" | tee -a "$SUM"; }
fail() { echo "FAIL $1${2:+ : $2}" | tee -a "$SUM"; FAILS=$((FAILS + 1)); }
gpu_free() {
  [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && { echo "GPU busy, stop" >&2; exit 3; }
  pgrep -x llama-server >/dev/null && { echo "llama-server running, stop" >&2; exit 3; }
  return 0
}
# run_engine OUT args... : one engine run, stdout -> OUT.out, stderr -> OUT.err (kept out of git)
run_engine() {
  local out="$1"; shift
  gpu_free
  taskset -c 0-3 "$E" -m "$M" --gpu-layers auto --temp 0 --seed 42 "$@" > "$out.out" 2> "$out.err"
  return $?
}
ids_of() { grep -o '"ids":\[[0-9,]*\]' "$1" | head -1; }
num_of() { grep -o "\"$2\":[0-9.]*" "$1" | head -1 | cut -d: -f2; }
BASE_ARGS=(--ctx 4096 -f "$PROMPT" --parse-special -n 128)

# ---- 1. T=1: the loop engine with one active pass is the base engine (ids, MTP path and the no-MTP path)
for cfgname in "p1:--loop-passes 1" "p3a1:--loop-passes 3 --loop-active 1"; do
  tag="${cfgname%%:*}"; args="${cfgname#*:}"
  run_engine "$R/inv_t1_$tag" "${BASE_ARGS[@]}" $args; rc=$?
  ids_of "$R/inv_t1_$tag.out" > "$R/inv_t1_$tag.ids"
  [ $rc -eq 0 ] && cmp -s "$R/inv_t1_$tag.ids" "$R/base_ids_mtp.txt" && pass "T=1 ($args) ids == base (default flags)" || fail "T=1 ($args) ids == base (default flags)" "rc=$rc"
  run_engine "$R/inv_t1n_$tag" "${BASE_ARGS[@]}" --mtp-steps 0 $args; rc=$?
  ids_of "$R/inv_t1n_$tag.out" > "$R/inv_t1n_$tag.ids"
  [ $rc -eq 0 ] && cmp -s "$R/inv_t1n_$tag.ids" "$R/base_ids_nomtp.txt" && pass "T=1 ($args) ids == base (--mtp-steps 0)" || fail "T=1 ($args) ids == base (--mtp-steps 0)" "rc=$rc"
done
if [ -f "$HEAD" ]; then
  run_engine "$R/inv_t1h" "${BASE_ARGS[@]}" --mtp-gguf "$HEAD" --mtp-steps 2 --mtp-adaptive 0 --loop-passes 3 --loop-active 1; rc=$?
  ids_of "$R/inv_t1h.out" > "$R/inv_t1h.ids"
  [ $rc -eq 0 ] && cmp -s "$R/inv_t1h.ids" "$R/base_ids_nomtp.txt" && pass "T=1 (loop engine, Bonsai MTP head, 2 drafts) ids == base" || fail "T=1 (loop engine, Bonsai MTP head, 2 drafts) ids == base" "rc=$rc"
fi

# ---- 2. cached decode ~ prefill, chunk invariance, verification batch == single steps, per adapter and active pass count 1..3
for A in v3.1 v3; do
  gpu_free
  taskset -c 0-3 build/loop_invariants_test "$M" $A cached 3 > "$R/inv_cached_$A.txt" 2>&1
  tail -1 "$R/inv_cached_$A.txt" | grep -q "0 failed -> PASS" && pass "cached/chunk/batch invariants ($A, passes 1..3)" "$(tail -1 "$R/inv_cached_$A.txt")" || fail "cached/chunk/batch invariants ($A)" "see $R/inv_cached_$A.txt"
done

# ---- 3. DeltaNet snapshot + rollback of a verification batch, pass copies included
if [ -f "$HEAD" ]; then
  for A in v3.1 v3; do
    gpu_free
    taskset -c 0-3 build/loop_invariants_test "$M" $A rollback 3 "$HEAD" > "$R/inv_rollback_$A.txt" 2>&1
    tail -1 "$R/inv_rollback_$A.txt" | grep -q "0 failed -> PASS" && pass "rollback ($A, passes 1..3, batches 2/3/5, keep 1..3, other rejected tokens, MTP calls in between)" "$(tail -1 "$R/inv_rollback_$A.txt")" || fail "rollback ($A)" "see $R/inv_rollback_$A.txt"
  done
  # ---- 3b. the generator's verification loop replayed against greedy decode (bit for bit), and the real Generator inside one engine:
  # ids without MTP == 2 drafts == adaptive (passes 1..3). One engine = one plan: two CLI runs with and without a head plan different
  # verify_t, so their prefill attention sums in another order (E-L9) and a near tie may flip between them.
  PR="bench/results/bonsai25_vs_2/prompts"
  gpu_free
  taskset -c 0-3 build/loop_invariants_test "$M" v3.1 replay 3 "$HEAD" 248 "$PR/coding_chat.txt" > "$R/inv_replay.txt" 2>&1
  tail -1 "$R/inv_replay.txt" | grep -q "0 failed -> PASS" && pass "verification loop replay == greedy (passes 1..3, bit-identical)" "$(tail -1 "$R/inv_replay.txt")" || fail "verification loop replay" "see $R/inv_replay.txt"
  for P in coding_chat id_chat; do
    gpu_free
    taskset -c 0-3 build/loop_invariants_test "$M" v3.1 gen 3 "$HEAD" 256 "$PR/$P.txt" > "$R/inv_gen_$P.txt" 2>&1
    tail -1 "$R/inv_gen_$P.txt" | grep -q "0 failed -> PASS" && pass "Generator MTP lossless in one engine ($P, passes 1..3, 2 drafts + adaptive)" "$(tail -1 "$R/inv_gen_$P.txt")" || fail "Generator MTP lossless ($P)" "see $R/inv_gen_$P.txt"
  done

  # ---- 4. MTP lossless across two CLI runs: ids with the Bonsai head (2 drafts, fixed) == ids without MTP, at T=2 and T=3 (LRU prompt;
  # two engine plans, see 3b); acceptance recorded
  for T in 2 3; do
    run_engine "$R/inv_mtp_T${T}_off" "${BASE_ARGS[@]}" --loop-passes $T --mtp-steps 0
    run_engine "$R/inv_mtp_T${T}_on" "${BASE_ARGS[@]}" --loop-passes $T --mtp-gguf "$HEAD" --mtp-steps 2 --mtp-adaptive 0
    a="$(ids_of "$R/inv_mtp_T${T}_off.out")"; b="$(ids_of "$R/inv_mtp_T${T}_on.out")"
    dn="$(num_of "$R/inv_mtp_T${T}_on.out" draft_n)"; da="$(num_of "$R/inv_mtp_T${T}_on.out" draft_n_accepted)"
    ha="$(num_of "$R/inv_mtp_T${T}_on.out" heap_allocs_in_decode_forward)"
    [ -n "$a" ] && [ "$a" = "$b" ] && pass "MTP lossless at T=$T (ids with 2 drafts == without)" "drafts $da accepted of $dn" || fail "MTP lossless at T=$T" "see $R/inv_mtp_T${T}_*.out"
    [ "$ha" = "0" ] && pass "no heap allocation in the decode forward at T=$T (alloc guard)" || fail "no heap allocation in the decode forward at T=$T" "heap_allocs=$ha"
  done
else
  echo "NOTE MTP head $HEAD absent: rollback and MTP lossless checks skipped" | tee -a "$SUM"
fi

# ---- 5. state files: round trip at T=2 (ids and first logits row bit-identical, prefix fully reused), cross refusals
printf ' The cache keeps the usage order in a list.' > /tmp/loop_cont.txt
run_engine "$R/inv_state_T2" --ctx 4096 -f "$PROMPT" --parse-special -n 24 --loop-passes 2 --state-test /tmp/loop_T2.state --cont-file /tmp/loop_cont.txt; rc=$?
grep -q "state round trip: tokens identical, first logits row bit-identical -> PASS" "$R/inv_state_T2.out" && [ $rc -eq 0 ] && pass "state round trip at T=2" || fail "state round trip at T=2" "rc=$rc"
rm -f /tmp/loop_T2.state
run_engine "$R/inv_state_base" --ctx 4096 -f "$PROMPT" --parse-special --state-save /tmp/loop_base.state
run_engine "$R/inv_state_T2save" --ctx 4096 -f "$PROMPT" --parse-special --loop-passes 2 --state-save /tmp/loop_T2.state
run_engine "$R/inv_state_refuse1" --ctx 4096 -f "$PROMPT" --parse-special -n 4 --loop-passes 2 --state-load /tmp/loop_base.state; rc1=$?
run_engine "$R/inv_state_refuse2" --ctx 4096 -f "$PROMPT" --parse-special -n 4 --state-load /tmp/loop_T2.state; rc2=$?
run_engine "$R/inv_state_refuse3" --ctx 4096 -f "$PROMPT" --parse-special -n 4 --loop-passes 3 --state-load /tmp/loop_T2.state; rc3=$?
run_engine "$R/inv_state_ok" --ctx 4096 -f "$PROMPT" --parse-special -n 4 --loop-passes 2 --state-load /tmp/loop_T2.state; rc4=$?
{ [ $rc1 -ne 0 ] && grep -qi "fingerprint\|state" "$R/inv_state_refuse1.err"; } && pass "a base state is refused by a looped engine" "rc=$rc1: $(grep -i 'state' "$R/inv_state_refuse1.err" | tail -1)" || fail "a base state is refused by a looped engine" "rc=$rc1"
[ $rc2 -ne 0 ] && pass "a looped state is refused by the base engine" "rc=$rc2" || fail "a looped state is refused by the base engine" "rc=$rc2"
[ $rc3 -ne 0 ] && pass "a T=2 state is refused by a T=3 engine" "rc=$rc3" || fail "a T=2 state is refused by a T=3 engine" "rc=$rc3"
[ $rc4 -eq 0 ] && pass "a T=2 state loads into a T=2 engine" || fail "a T=2 state loads into a T=2 engine" "rc=$rc4"
rm -f /tmp/loop_base.state /tmp/loop_T2.state

# ---- 6. server at --loop-passes 2: completion, multi-turn prefix reuse, /v1/state/save, restart with --state-load: the next turn
# continues from the loaded state (prefix reused, the model remembers it) and a fresh request gives the same answer as before
SPORT=8791
PROMPT_JSON='{"model":"x","messages":[{"role":"user","content":"Write a Python class LRUCache with get and put in O(1)."}],"max_tokens":24,"temperature":0,"seed":42}'
start_server() {   # $1 = log base, rest = extra args
  local log="$1"; shift
  gpu_free
  taskset -c 0-3 "$E" -m "$M" --gpu-layers auto --ctx 4096 --server --port $SPORT --loop-passes 2 "$@" > "$log.out" 2> "$log.err" &
  SPID=$!
  for _ in $(seq 1 240); do curl -s "http://127.0.0.1:$SPORT/health" >/dev/null 2>&1 && return 0; kill -0 $SPID 2>/dev/null || return 1; sleep 1; done
  return 1
}
rm -f /tmp/loop_srv.state "$R/inv_server_memo.json"
if start_server "$R/inv_server1" --state-save /tmp/loop_srv.state; then
  curl -s -m 600 -H 'content-type: application/json' -d "$PROMPT_JSON" "http://127.0.0.1:$SPORT/v1/chat/completions" > "$R/inv_server_c1.json"
  # multi-turn on the same server: the cached prefix (the per-pass caches included) is reused, and the answer equals a full prefill.
  # The last request (the memo turn) is what /v1/state/save writes; the shutdown save afterwards writes the same session.
  python3 - "$SPORT" "$R/inv_server_mt.txt" "$R/inv_server_memo.json" <<'PY'
import http.client, json, sys
port, out, memo = int(sys.argv[1]), sys.argv[2], sys.argv[3]
def post(body):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=900)
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"content-type": "application/json"})
    return json.loads(c.getresponse().read())
m1 = [{"role": "user", "content": "My name is Zorblax. Please remember it and reply with just OK."}]
b = {"model": "x", "max_tokens": 12, "temperature": 0, "seed": 42, "enable_thinking": False}
a1 = post(dict(b, messages=m1))["choices"][0]["message"]["content"]
m2 = m1 + [{"role": "assistant", "content": a1}, {"role": "user", "content": "What is my name? Reply with only the name."}]
j2 = post(dict(b, messages=m2))
j3 = post(dict(b, messages=m2, cache_prompt=False))
a2, a3 = j2["choices"][0]["message"]["content"], j3["choices"][0]["message"]["content"]
ok = j2["x_stats"]["reused_tokens"] > 0 and j3["x_stats"]["reused_tokens"] == 0 and a2 == a3
open(out, "w").write("%s reused %s of %s | cached answer %r | full prefill answer %r\n" % ("PASS" if ok else "FAIL", j2["x_stats"]["reused_tokens"], j2["x_stats"]["prompt_tokens"], a2, a3))
mm = [{"role": "user", "content": "Remember the code word ORCHID-77. Reply with OK."}]
am = post(dict(b, messages=mm))["choices"][0]["message"]["content"]
json.dump({"messages": mm + [{"role": "assistant", "content": am}]}, open(memo, "w"))
PY
  head -c 300 "$R/inv_server_mt.txt" | grep -q '^PASS' && pass "server multi-turn at --loop-passes 2: prefix reused, answer == full prefill" "$(head -c 160 "$R/inv_server_mt.txt")" || fail "server multi-turn at --loop-passes 2" "$(head -c 200 "$R/inv_server_mt.txt")"
  curl -s -m 600 -X POST "http://127.0.0.1:$SPORT/v1/state/save" > "$R/inv_server_save.json"
  kill -INT $SPID; wait $SPID 2>/dev/null
  c1="$(python3 -c "import json,sys;print(json.load(open('$R/inv_server_c1.json'))['choices'][0]['message']['content'])" 2>/dev/null)"
  [ -n "$c1" ] && pass "server completion at --loop-passes 2" "$(echo "$c1" | head -c 60 | tr '\n' ' ')" || fail "server completion at --loop-passes 2"
  grep -q '"status":"ok"' "$R/inv_server_save.json" && [ -s /tmp/loop_srv.state ] && pass "server /v1/state/save at --loop-passes 2" "$(cat "$R/inv_server_save.json" | head -c 120)" || fail "server /v1/state/save at --loop-passes 2" "$(head -c 200 "$R/inv_server_save.json")"
  if [ -s "$R/inv_server_memo.json" ] && start_server "$R/inv_server2" --state-load /tmp/loop_srv.state; then
    python3 - "$SPORT" "$R/inv_server_load.txt" "$R/inv_server_memo.json" "$R/inv_server_save.json" <<'PY'
import http.client, json, sys
port, out, memo, save = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
c = http.client.HTTPConnection("127.0.0.1", port, timeout=900)
msgs = json.load(open(memo))["messages"] + [{"role": "user", "content": "What was the code word? Reply with only the code word."}]
c.request("POST", "/v1/chat/completions", json.dumps({"model": "x", "max_tokens": 12, "temperature": 0, "seed": 42, "enable_thinking": False,
          "messages": msgs}), {"content-type": "application/json"})
j = json.loads(c.getresponse().read())
x, ans, saved = j["x_stats"], j["choices"][0]["message"]["content"], json.load(open(save)).get("tokens", 0)
ok = x["reused_tokens"] > 0 and x["reused_tokens"] == saved and "ORCHID" in ans
open(out, "w").write("%s reused %s (%s) of %s, saved %s | answer %r\n" % ("PASS" if ok else "FAIL", x["reused_tokens"], x.get("reuse"), x["prompt_tokens"], saved, ans))
PY
    head -c 300 "$R/inv_server_load.txt" | grep -q '^PASS' && pass "after --state-load the next turn continues from the loaded state (all saved tokens reused, remembered)" "$(head -c 160 "$R/inv_server_load.txt")" || fail "after --state-load the next turn continues from the loaded state" "$(head -c 200 "$R/inv_server_load.txt")"
    curl -s -m 600 -H 'content-type: application/json' -d "$PROMPT_JSON" "http://127.0.0.1:$SPORT/v1/chat/completions" > "$R/inv_server_c2.json"
    kill -INT $SPID; wait $SPID 2>/dev/null
    c2="$(python3 -c "import json,sys;print(json.load(open('$R/inv_server_c2.json'))['choices'][0]['message']['content'])" 2>/dev/null)"
    [ -n "$c2" ] && [ "$c1" = "$c2" ] && pass "server answer after --state-load equals the first answer (fresh prompt)" || fail "server answer after --state-load equals the first answer"
  else
    fail "server restart with --state-load at --loop-passes 2"
  fi
else
  kill $SPID 2>/dev/null; fail "server start at --loop-passes 2" "see $R/inv_server1.err"
fi
rm -f /tmp/loop_srv.state

# ---- 7. planner: refusal with the largest fitting context, and --fit-ctx-for-gpu-head 1 lowering it
run_engine "$R/inv_plan_refuse" --ctx 110000 -n 1 -p hi --loop-passes 2; rc=$?
[ $rc -ne 0 ] && grep -q "largest context that fits" "$R/inv_plan_refuse.err" && pass "--loop-passes 2 --ctx 110000 is refused with the largest fitting context" "$(grep -o 'largest context that fits: [0-9]*' "$R/inv_plan_refuse.err" | head -1)" || fail "--loop-passes 2 --ctx 110000 refusal" "rc=$rc"
run_engine "$R/inv_plan_fit" --ctx 110000 -n 4 -p hi --loop-passes 2 --fit-ctx-for-gpu-head 1; rc=$?
[ $rc -eq 0 ] && grep -q "ctx lowered from 110000" "$R/inv_plan_fit.err" && pass "--fit-ctx-for-gpu-head 1 lowers the context for the loop" "$(grep -o 'ctx lowered from [0-9]* to [0-9]*' "$R/inv_plan_fit.err" | head -1)" || fail "--fit-ctx-for-gpu-head 1 for the loop" "rc=$rc"
run_engine "$R/inv_plan_nolayers" --ctx 4096 -n 1 -p hi --loop-passes 2 --gpu-layers 40; rc=$?
[ $rc -ne 0 ] && pass "--loop-passes 2 --gpu-layers 40 is refused" || fail "--loop-passes 2 --gpu-layers 40 refusal" "rc=$rc"
run_engine "$R/inv_plan_noad" --ctx 4096 -n 1 -p hi --loop-passes 2 --loop-adapter /nonexistent/x.safetensors; rc=$?
[ $rc -ne 0 ] && pass "a missing adapter file is refused" || fail "missing adapter refusal" "rc=$rc"
run_engine "$R/inv_plan_p9" --ctx 4096 -n 1 -p hi --loop-passes 9; rc=$?
[ $rc -ne 0 ] && pass "--loop-passes 9 is refused" || fail "--loop-passes 9 refusal" "rc=$rc"
# loop options are validated at every pass count (not ignored at --loop-passes 1)
for bad in "--loop-active 2" "--loop-passes 2 --loop-active 3" "--loop-cd-ref last" "--loop-cd-omega nan"; do
  tag="$(echo "$bad" | tr -c 'a-z0-9' '_')"
  run_engine "$R/inv_plan_bad$tag" --ctx 4096 -n 1 -p hi $bad; rc=$?
  [ $rc -ne 0 ] && grep -q "loop-" "$R/inv_plan_bad$tag.err" && pass "$bad is refused" "$(grep -o 'error: .*' "$R/inv_plan_bad$tag.err" | head -1)" || fail "$bad refusal" "rc=$rc"
done

# ---- 8. mapping experiment: NLL of the first 2048 tokens of README.md, derived head mapping vs identity (not shipped: test-only flag)
if [ "${1:-}" != "quick" ]; then
  for ID in 0 1; do
    gpu_free
    taskset -c 0-3 build/loop_invariants_test "$M" v3.1 nll 3 README.md 2048 $ID > "$R/nll_v3.1_id$ID.txt" 2>&1
  done
  grep -h "^NLL" "$R"/nll_v3.1_id*.txt | tee -a "$SUM"
fi

echo "---- $FAILS failed" | tee -a "$SUM"
[ $FAILS -eq 0 ]
