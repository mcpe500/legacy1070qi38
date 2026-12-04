#!/usr/bin/env bash
# One llama-bench run (upstream llama.cpp build) with peak-VRAM sampling. Refuses to start if another GPU program is running.
# Usage: run_bench.sh NAME MODEL [extra llama-bench args...]
# Output: results/NAME.json (llama-bench JSON), results/NAME.txt (stderr + peak VRAM), results/NAME.cmd (exact command)
set -u
here="$(cd "$(dirname "$0")" && pwd)"
P="${LLAMA_BIN:-$HOME/llama-upstream/build-cuda61/bin}"
name="$1"; model="$2"; shift 2
out="$here/results"; mkdir -p "$out"
if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then echo "GPU busy, refusing to run $name"; exit 3; fi
cmd=(taskset -c 0-3 "$P/llama-bench" -m "$model" -t 4 -o json "$@")
printf '%q ' "${cmd[@]}" > "$out/$name.cmd"; echo >> "$out/$name.cmd"
peak=0
( while :; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; sleep 0.25; done ) > "$out/$name.vram" 2>/dev/null &
mon=$!
LD_LIBRARY_PATH="$P" "${cmd[@]}" > "$out/$name.json" 2> "$out/$name.txt"
rc=$?
kill $mon 2>/dev/null; wait $mon 2>/dev/null
peak=$(sort -n "$out/$name.vram" | tail -1)
echo "rc=$rc peak_vram_mib=$peak" >> "$out/$name.txt"
echo "$name rc=$rc peak_vram_mib=$peak"
python3 - "$out/$name.json" <<'EOF'
import json, sys
try: rows = json.load(open(sys.argv[1]))
except Exception as e: print("  no json:", e); sys.exit()
for r in rows:
    t = f"pp{r['n_prompt']}" if r['n_prompt'] else f"tg{r['n_gen']}"
    print(f"  {t} d{r.get('n_depth',0)} ngl{r['n_gpu_layers']} ctk={r['type_k']} ctv={r['type_v']} fa={r['flash_attn']}: {r['avg_ts']:.2f} ± {r['stddev_ts']:.2f} tok/s")
EOF
exit $rc
