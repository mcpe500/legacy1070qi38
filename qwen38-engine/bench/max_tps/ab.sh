#!/usr/bin/env bash
# Interleaved A/B of one engine switch: ab.sh NAME "ENV_A" "ENV_B" ROUNDS MODE   (MODE = noise | depth | prefill | mtp | qres)
# ENV_A / ENV_B are "K=V K=V" strings ("-" = no extra env). Runs A,B,A,B,... through run.sh (one GPU job at a time), tags
# <NAME>A<i> / <NAME>B<i>, then prints the per-config medians with bench/max_tps/ab_summary.py. ENGINE overrides the binary.
set -u
here="$(cd "$(dirname "$0")" && pwd)"
n="$1"; ea="$2"; eb="$3"; rounds="${4:-3}"; mode="${5:-noise}"
[ "$ea" = "-" ] && ea=""; [ "$eb" = "-" ] && eb=""
for i in $(seq 1 "$rounds"); do
  EXTRA_ENV="$ea" REPEATS=1 "$here/run.sh" "${n}A$i" "$mode" || exit $?
  EXTRA_ENV="$eb" REPEATS=1 "$here/run.sh" "${n}B$i" "$mode" || exit $?
done
python3 "$here/ab_summary.py" "$n" "$rounds"
