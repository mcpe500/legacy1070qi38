#!/usr/bin/env bash
# FEAT-RK regression gates for the current build/: sass gate, unit tests, LRU ids vs base ids (no MTP, MTP 2, adaptive MTP 2), server_test (+ QWEN_MT_DOT=0),
# looped_invariants quick. Usage: rk_gates.sh TAG [skip_server]   Output: results/TAG_*.txt and results/TAG_gates_summary.txt
set -u
cd "$(dirname "$0")/../.."
TAG="${1:?tag}"; R=bench/max_tps/results; S="$R/${TAG}_gates_summary.txt"; : > "$S"
HEAD=$HOME/kiro-tmp/bonsai25/b25_head_blk64.gguf
gpu_free() { [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && ! pgrep -x llama-server >/dev/null; }
say() { echo "$*" | tee -a "$S"; }
scripts/sass_gate.sh > "$R/${TAG}_sass_gate.txt" 2>&1; say "sass_gate rc=$? $(tail -1 "$R/${TAG}_sass_gate.txt")"
for t in foundation_test mt_dot_test dfly2_select_test loop_adapter_test stop_filter_test argmax_test ternary_ab_test ptq1_lpg_test ptq1_multi_test head_argmax_test head_topk_test dn_rollback_test dn_rec_ab_test attn_long_test verify_t17_test f16_cvt_exhaustive; do
  gpu_free || { say "GPU busy"; exit 3; }
  taskset -c 0-3 build/$t > "$R/${TAG}_unit_$t.txt" 2>&1; rc=$?; say "$t rc=$rc $(tail -1 "$R/${TAG}_unit_$t.txt" | cut -c1-160)"
done
ids() { gpu_free || { say "GPU busy"; exit 3; }; bench/looped_bonsai25/ids_run.sh build/qwen38-engine "$R/${TAG}_ids_$1.txt" "${@:2}" > /dev/null; if cmp -s "$R/${TAG}_ids_$1.txt" "$R/$2"; then say "ids $1 == $2"; else say "ids $1 DIFFER from $2"; fi; }
ids_nomtp() { gpu_free || exit 3; bench/looped_bonsai25/ids_run.sh build/qwen38-engine "$R/${TAG}_ids_nomtp.txt" --mtp-steps 0 >/dev/null; cmp -s "$R/${TAG}_ids_nomtp.txt" "$R/base_ids_nomtp.txt" && say "ids nomtp == base" || say "ids nomtp DIFFER"; }
ids_nomtp
gpu_free || exit 3; bench/looped_bonsai25/ids_run.sh build/qwen38-engine "$R/${TAG}_ids_mtp.txt" --mtp-gguf "$HEAD" --mtp-adaptive 0 --mtp-steps 2 >/dev/null; cmp -s "$R/${TAG}_ids_mtp.txt" "$R/base_ids_mtp.txt" && say "ids mtp2 == base" || say "ids mtp2 DIFFER"
gpu_free || exit 3; bench/looped_bonsai25/ids_run.sh build/qwen38-engine "$R/${TAG}_ids_mtp_adaptive.txt" --mtp-gguf "$HEAD" --mtp-adaptive 1 --mtp-steps 2 >/dev/null; cmp -s "$R/${TAG}_ids_mtp_adaptive.txt" "$R/base_ids_mtp.txt" && say "ids mtp2 adaptive == base" || say "ids mtp2 adaptive DIFFER"
if [ "${2:-}" != "skip_server" ]; then
  gpu_free || exit 3; python3 tests/server_test.py > "$R/${TAG}_server_test.txt" 2>&1; say "server_test rc=$? $(grep '^result' "$R/${TAG}_server_test.txt")"
  gpu_free || exit 3; QWEN_MT_DOT=0 python3 tests/server_test.py > "$R/${TAG}_server_test_mtdot0.txt" 2>&1; say "server_test MT_DOT=0 rc=$? $(grep '^result' "$R/${TAG}_server_test_mtdot0.txt")"
fi
gpu_free || exit 3; tests/looped_invariants.sh quick > "$R/${TAG}_looped_invariants_quick.txt" 2>&1; say "looped_invariants quick rc=$? $(tail -2 "$R/${TAG}_looped_invariants_quick.txt" | tr '\n' ' ' | cut -c1-200)"
say "DONE"
