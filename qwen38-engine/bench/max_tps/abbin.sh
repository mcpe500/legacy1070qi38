#!/usr/bin/env bash
# Interleaved A/B of two engine binaries: abbin.sh NAME BIN_A BIN_B ROUNDS MODE ["ENV_A" ["ENV_B"]]   (tags NAMEA<i> / NAMEB<i>, summary via ab_summary.py)
set -u
here="$(cd "$(dirname "$0")" && pwd)"
n="$1"; ba="$2"; bb="$3"; rounds="${4:-3}"; mode="${5:-noise}"; ea="${6:--}"; eb="${7:--}"
[ "$ea" = "-" ] && ea=""; [ "$eb" = "-" ] && eb=""
for i in $(seq 1 "$rounds"); do
  ENGINE="$ba" EXTRA_ENV="$ea" REPEATS=1 "$here/run.sh" "${n}A$i" "$mode" || exit $?
  ENGINE="$bb" EXTRA_ENV="$eb" REPEATS=1 "$here/run.sh" "${n}B$i" "$mode" || exit $?
done
python3 "$here/ab_summary.py" "$n" "$rounds"
