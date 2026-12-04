#!/usr/bin/env bash
# start.sh — the one command of the release tarball (issue #87): check the machine, fetch the model
# when it is missing, start the engine, and print the READY block with the URLs. No compiler, no
# CMake, no config file, no required flags. Every option has an env default; nothing must be edited.
#
#   ./start.sh                      # defaults below
#   HOST=127.0.0.1 ./start.sh       # loopback only (no LAN)
#   PORT=9000 CTX=8192 ./start.sh   # the other knobs
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

MODEL="${MODEL:-$HOME/models/27b-bonsai-2.5/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf}"
HOST="${HOST:-0.0.0.0}"   # LAN on purpose: the demo opens the WebUI from the phone (issue #80)
PORT="${PORT:-8080}"
CTX="${CTX:-4096}"

fail() {   # a human message plus the next step, never a stack trace (issue #87)
    echo "ERROR: $1"
    echo "NEXT STEP: $2"
    exit 1
}

# ---- machine checks -----------------------------------------------------------
command -v nvidia-smi >/dev/null 2>&1 ||
    fail "nvidia-smi not found" "Install NVIDIA driver 560 or later for CUDA 12.6, then try again."
nvidia-smi >/dev/null 2>&1 ||
    fail "The GPU driver did not respond (NVML)" "Reboot to reload the driver, then try again."
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)
[ "$CC" = "6.1" ] ||
    fail "GPU $GPU has compute capability $CC; this binary requires 6.1 (GTX 10xx)" \
        "Build from source with -DCMAKE_CUDA_ARCHITECTURES=<cc>. See README.txt."
VRAM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
[ "$VRAM" -ge 7373 ] ||
    fail "The GPU has ${VRAM} MiB of VRAM; 7373 MiB is required" \
        "Use a compatible card with 8 GB of VRAM."
free -g | awk '/Mem/ { exit !($7 >= 11) }' ||
    fail "Less than about 11 GB of RAM is available" \
        "Close memory-intensive applications or add swap to make room for the model and its buffers."
[ -x "$ROOT/qwen38-engine" ] ||
    fail "qwen38-engine executable not found in $ROOT" \
        "Extract the entire archive and keep its files together."

# ---- model --------------------------------------------------------------------
if [ ! -s "$MODEL" ]; then
    echo "Model missing. Starting the one-time 6 GB download; interrupted downloads can resume."
    ./get_models.sh bonsai25 || fail "Model download failed" "Check your connection, then run ./start.sh again."
fi
[ -s "$MODEL" ] || fail "Model not found: $MODEL" "Run ./get_models.sh bonsai25, then run ./start.sh again."

# ---- auth (engine >= #78): probe the flag instead of hard-coding it -----------
KEYARGS=()
if ./qwen38-engine --help 2>&1 | grep -q -- '--api-key'; then
    KEYARGS=(--api-key auto)   # random key, printed once by the engine
fi

if [ "$HOST" = "0.0.0.0" ]; then
    IP=$(hostname -I 2>/dev/null | awk '{print $1}')
    IP=${IP:-127.0.0.1}
else
    IP=$HOST
fi

echo "GPU $GPU · compute $CC · VRAM ${VRAM} MiB · model $(basename "$MODEL") · ctx $CTX"
echo "Starting the engine at http://$IP:$PORT (Ctrl-C to stop)..."

# ---- run the engine and wait for readiness ------------------------------------
./qwen38-engine -m "$MODEL" --server --host "$HOST" --port "$PORT" --ctx "$CTX" \
    ${KEYARGS+"${KEYARGS[@]}"} &
PID=$!
trap 'kill "$PID" 2>/dev/null' INT TERM
for _ in $(seq 1 120); do
    curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break
    kill -0 "$PID" 2>/dev/null || fail "The engine stopped during startup" "Check the engine output above."
    sleep 1
done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 ||
    fail "The engine was not ready within 120 seconds" "Try again. If it recurs, include the engine output in an issue."

cat <<EOF

READY — qwen38-engine is accepting requests.
  WebUI   http://$IP:$PORT/
  Admin   http://$IP:$PORT/admin   (QR and API key; key printed above)
  LAN     http://$IP:$PORT  ·  This machine: http://127.0.0.1:$PORT
  Stop: Ctrl-C
EOF
wait "$PID"
