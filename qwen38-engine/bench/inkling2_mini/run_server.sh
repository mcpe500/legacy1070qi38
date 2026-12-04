#!/usr/bin/env bash
# Start llama-server (upstream build) with the given args, send fixed chat requests (temp 0, seed 42), save timings, stop it.
# Usage: run_server.sh NAME MODEL [extra llama-server args...]
# Output: results/NAME.server.log, results/NAME.<prompt>.json (full response), results/NAME.cmd, one summary line per prompt.
set -u
here="$(cd "$(dirname "$0")" && pwd)"
P="${LLAMA_BIN:-$HOME/llama-upstream/build-cuda61/bin}"
name="$1"; model="$2"; shift 2
out="$here/results"; mkdir -p "$out"
port="${PORT:-18080}"
N="${N:-256}"
if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then echo "GPU busy, refusing to run $name"; exit 3; fi
cmd=(taskset -c 0-3 "$P/llama-server" -m "$model" -t 4 --host 127.0.0.1 --port "$port" --no-webui -np 1 "$@")
printf '%q ' "${cmd[@]}" > "$out/$name.cmd"; echo >> "$out/$name.cmd"
LD_LIBRARY_PATH="$P" "${cmd[@]}" > "$out/$name.server.log" 2>&1 &
srv=$!
( while kill -0 $srv 2>/dev/null; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; sleep 0.5; done ) > "$out/$name.vram" 2>/dev/null &
mon=$!
for i in $(seq 1 600); do curl -sf "http://127.0.0.1:$port/health" >/dev/null && break; kill -0 $srv 2>/dev/null || break; sleep 1; done
if ! curl -sf "http://127.0.0.1:$port/health" >/dev/null; then echo "$name: server did not start (see $out/$name.server.log)"; tail -5 "$out/$name.server.log"; kill $srv $mon 2>/dev/null; exit 1; fi
declare -A prompts=(
  [code]="Write a Python class LRUCache with get and put in O(1), with docstrings and a short usage example."
  [explain]="Explain how a hash map works, including collisions and resizing, in about 200 words."
  [id]="Jelaskan dalam bahasa Indonesia apa itu GPU dan kenapa GPU cepat untuk deep learning, sekitar 200 kata."
)
for k in code explain id; do
  body=$(python3 -c 'import json,sys; print(json.dumps({"messages":[{"role":"user","content":sys.argv[1]}],"max_tokens":int(sys.argv[2]),"temperature":0,"seed":42,"stream":False}))' "${prompts[$k]}" "$N")
  curl -s "http://127.0.0.1:$port/v1/chat/completions" -H 'Content-Type: application/json' -d "$body" > "$out/$name.$k.json"
  python3 - "$out/$name.$k.json" "$name" "$k" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1])); t = d.get("timings", {})
acc = f" draft {t.get('draft_n_accepted')}/{t.get('draft_n')}" if t.get("draft_n") else ""
print(f"{sys.argv[2]} {sys.argv[3]}: gen {t.get('predicted_n')} tok {t.get('predicted_per_second', 0):.2f} tok/s, prompt {t.get('prompt_n')} tok {t.get('prompt_per_second', 0):.1f} tok/s{acc}")
EOF
done
kill $srv 2>/dev/null; wait $srv 2>/dev/null; kill $mon 2>/dev/null
echo "$name peak_vram_mib=$(sort -n "$out/$name.vram" | tail -1)"
