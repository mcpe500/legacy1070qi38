#!/usr/bin/env bash
# start.sh — the one command of the release tarball (issue #87): check the machine, fetch the model
# when it is missing, start the engine, and print the SIAP block with the URLs. No compiler, no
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
    echo "GAGAL: $1"
    echo "LANGKAH: $2"
    exit 1
}

# ---- machine checks -----------------------------------------------------------
command -v nvidia-smi >/dev/null 2>&1 ||
    fail "nvidia-smi tidak ada" "pasang driver NVIDIA >= 560 (karena CUDA 12.6), lalu jalankan lagi"
nvidia-smi >/dev/null 2>&1 ||
    fail "driver GPU tidak merespons (NVML)" "driver dan library tidak sinkron — reboot mesin, lalu jalankan lagi"
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)
[ "$CC" = "6.1" ] ||
    fail "GPU $GPU punya compute capability $CC, binary ini hanya untuk 6.1 (GTX 10xx)" \
        "build sendiri dengan -DCMAKE_CUDA_ARCHITECTURES=<cc> — lihat README.txt"
VRAM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
[ "$VRAM" -ge 7373 ] ||
    fail "VRAM ${VRAM} MiB, di bawah budget 7373 MiB" \
        "tutup aplikasi lain yang memakai GPU (nvidia-smi) atau pakai kartu 8 GB"
free -g | awk '/Mem/ { exit !($7 >= 11) }' ||
    fail "RAM tersedia kurang dari ~11 GB" \
        "model 6 GB + arena butuh ruang; tutup aplikasi besar atau tambah swap"
[ -x "$ROOT/qwen38-engine" ] ||
    fail "binary qwen38-engine tidak ditemukan di $ROOT" \
        "ekstrak tarball utuh (tar xf ...), semua file harus tetap satu folder"

# ---- model --------------------------------------------------------------------
if [ ! -s "$MODEL" ]; then
    echo "model belum ada: mulai unduh 6 GB (sekali saja, lanjut kalau putus)..."
    ./get_models.sh bonsai25 || fail "unduhan model gagal" "cek koneksi, lalu jalankan ./start.sh lagi"
fi
[ -s "$MODEL" ] || fail "model tidak ditemukan: $MODEL" "jalankan ./get_models.sh bonsai25, lalu jalankan ./start.sh lagi"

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
echo "mulai engine di http://$IP:$PORT (Ctrl-C untuk berhenti)..."

# ---- run in the foreground; a background child is only used for the SIAP poll --
./qwen38-engine -m "$MODEL" --server --host "$HOST" --port "$PORT" --ctx "$CTX" \
    ${KEYARGS+"${KEYARGS[@]}"} &
PID=$!
trap 'kill "$PID" 2>/dev/null' INT TERM
for _ in $(seq 1 120); do
    curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break
    kill -0 "$PID" 2>/dev/null || fail "engine berhenti saat mulai" "baca pesan engine di atas"
    sleep 1
done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 ||
    fail "engine tidak siap dalam 120 s" "jalankan lagi; kalau berulang, laporkan keluaran engine di issue"

cat <<EOF

SIAP — qwen38-engine menerima request.
  WebUI   http://$IP:$PORT/
  Admin   http://$IP:$PORT/admin   (QR + API key; key tercetak di atas)
  Laptop  http://$IP:$PORT  ·  mesin ini: http://127.0.0.1:$PORT
  Berhenti: Ctrl-C
EOF
wait "$PID"
