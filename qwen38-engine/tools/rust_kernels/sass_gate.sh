#!/usr/bin/env bash
# SASS gate (AGENTS.md rule 8) for the Rust-produced cubin: IDP.4A present, zero HFMA2 / HMUL2 / HADD2. Usage: sass_gate.sh [cubin]
set -u
c="${1:-$(dirname "$0")/out/rk.cubin}"; N=/usr/local/cuda-12.6/bin
$N/cuobjdump -sass "$c" > /tmp/rk_sass.txt || exit 2
d=$(grep -c 'IDP\.4A' /tmp/rk_sass.txt); h=$(grep -cE 'HFMA2|HMUL2|HADD2' /tmp/rk_sass.txt)
echo "rust cubin $c: IDP.4A x$d, HFMA2/HMUL2/HADD2 x$h, kernels: $(grep -c 'Function :' /tmp/rk_sass.txt)"
[ "$d" -gt 0 ] && [ "$h" -eq 0 ] && echo "RUST SASS gate: PASS" || { echo "RUST SASS gate: FAIL"; exit 1; }
