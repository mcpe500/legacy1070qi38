#!/usr/bin/env bash
# start.sh — the one command of the release tarball (issue #87): check the machine, fetch the model
# when it is missing, start the engine, and print the SIAP block with the URLs. No compiler, no
# CMake, no config file, no required flags. Every option has an env default; nothing must be edited.
#
#   ./start.sh                      # defaults below (LAN, http, token)
#   HOST=127.0.0.1 ./start.sh       # loopback only (no LAN)
#   PORT=9000 CTX=8192 ./start.sh   # the other knobs
#   ./start.sh --public             # mode publik (issue #89): TLS di depan (Caddy), token + admin
#                                   # key, batas body/timeout/token; engine tetap di 127.0.0.1
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

MODE="lan"
for arg in "$@"; do
    case "$arg" in
        --public) MODE="public" ;;
        --lan) MODE="lan" ;;
        -h|--help)
            sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *) echo "GAGAL: argumen tidak dikenal: $arg"; echo "LANGKAH: pakai ./start.sh atau ./start.sh --public"; exit 1 ;;
    esac
done

MODEL="${MODEL:-$HOME/models/27b-bonsai-2.5/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf}"
HOST="${HOST:-0.0.0.0}"   # LAN on purpose: the demo opens the WebUI from the phone (issue #80)
PORT="${PORT:-8080}"
CTX="${CTX:-4096}"

# ---- mode publik (issue #89) ---------------------------------------------------
PUBLIC_PORT="${PUBLIC_PORT:-8443}"        # 443 butuh root atau setcap; 8443 jalan sebagai user biasa
PUBLIC_DOMAIN="${PUBLIC_DOMAIN:-}"        # isi nama domain untuk sertifikat Let's Encrypt otomatis
PUBLIC_HOST="${PUBLIC_HOST:-}"            # IP untuk mode CA lokal (tanpa domain)
MAX_BODY_MIB="${MAX_BODY_MIB:-32}"
NET_TIMEOUT_S="${NET_TIMEOUT_S:-900}"
MAX_TOKENS_CAP="${MAX_TOKENS_CAP:-4096}"
KEYFILE="${KEYFILE:-$HOME/.config/qwen38-client/keys.env}"
CADDY_DIR="${CADDY_DIR:-$HOME/.config/qwen38-client/caddy}"
CADDY_VERSION="${CADDY_VERSION:-2.11.9}"
CADDY_BIN="${CADDY_BIN:-}"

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

# ---- auth (engine >= #78): probe the flags instead of hard-coding them ---------
engine_has_flag() {   # true when the engine knows the flag; the engine prints "unknown argument: X"
    local flag="$1" out
    out=$(./qwen38-engine "$flag" "probe-nope" 2>&1 || true)
    case "$out" in
        *"unknown argument: $flag"*) return 1 ;;
        *) return 0 ;;
    esac
}
HAS_API_KEY=0
HAS_ADMIN_KEY=0
HAS_INSECURE=0
engine_has_flag --api-key && HAS_API_KEY=1
engine_has_flag --admin-key && HAS_ADMIN_KEY=1
engine_has_flag --insecure-no-auth && HAS_INSECURE=1

command -v openssl >/dev/null 2>&1 ||
    fail "openssl tidak ada" "pasang openssl, lalu jalankan ./start.sh lagi"
mkdir -p "$(dirname "$KEYFILE")"
chmod 700 "$(dirname "$KEYFILE")" 2>/dev/null || true
if [ -s "$KEYFILE" ]; then
    # shellcheck disable=SC1090
    . "$KEYFILE"
fi
[ -n "${QWEN38_API_KEY:-}" ] || QWEN38_API_KEY=$(openssl rand -hex 32)
[ -n "${QWEN38_ADMIN_KEY:-}" ] || QWEN38_ADMIN_KEY=$(openssl rand -hex 32)
umask 077
{
    echo "QWEN38_API_KEY=$QWEN38_API_KEY"
    echo "QWEN38_ADMIN_KEY=$QWEN38_ADMIN_KEY"
} > "$KEYFILE"
chmod 600 "$KEYFILE"

KEYARGS=()
if [ "$HAS_API_KEY" = "1" ]; then
    KEYARGS=(--api-key "$QWEN38_API_KEY")
    if [ "$HAS_ADMIN_KEY" = "1" ]; then
        KEYARGS+=(--admin-key "$QWEN38_ADMIN_KEY")
    fi
elif [ "$HAS_INSECURE" = "1" ]; then
    KEYARGS=(--insecure-no-auth)
    echo "PERINGATAN: engine ini tidak punya --api-key; jalan tanpa autentikasi (--insecure-no-auth)."
fi

if [ "$MODE" = "public" ]; then
    # The engine stays on this machine; only the TLS proxy is reachable from the network.
    [ "$HAS_API_KEY" = "1" ] ||
        fail "engine ini tidak punya --api-key" "pakai engine versi terbaru (rilis v0.1.0 atau lebih baru)"
    [ "$HAS_ADMIN_KEY" = "1" ] ||
        fail "engine ini tidak punya --admin-key" "pakai engine versi terbaru (rilis v0.1.0 atau lebih baru)"
    HOST="127.0.0.1"
    KEYARGS+=(--max-body-mib "$MAX_BODY_MIB" --net-timeout-s "$NET_TIMEOUT_S"
              --max-tokens-cap "$MAX_TOKENS_CAP")
fi

if [ "$HOST" = "0.0.0.0" ]; then
    IP=$(hostname -I 2>/dev/null | awk '{print $1}')
    IP=${IP:-127.0.0.1}
else
    IP=$HOST
fi

# ---- Caddy, the TLS proxy in front (issue #89) --------------------------------
caddy_bin=""
if [ -n "$CADDY_BIN" ] && [ -x "$CADDY_BIN" ]; then
    caddy_bin="$CADDY_BIN"
elif command -v caddy >/dev/null 2>&1; then
    caddy_bin="$(command -v caddy)"
elif [ -x "$HOME/.local/bin/caddy" ]; then
    caddy_bin="$HOME/.local/bin/caddy"
fi
if [ "$MODE" = "public" ] && [ -z "$caddy_bin" ]; then
    echo "Caddy belum ada: mengunduh v$CADDY_VERSION (sekali saja)..."
    mkdir -p "$HOME/.local/bin"
    tmp=$(mktemp -d)
    if curl -fsSL -o "$tmp/caddy.tar.gz" \
        "https://github.com/caddyserver/caddy/releases/download/v$CADDY_VERSION/caddy_${CADDY_VERSION}_linux_amd64.tar.gz" &&
        tar xzf "$tmp/caddy.tar.gz" -C "$tmp" caddy; then
        mv "$tmp/caddy" "$HOME/.local/bin/caddy"
        chmod 755 "$HOME/.local/bin/caddy"
        caddy_bin="$HOME/.local/bin/caddy"
    else
        rm -rf "$tmp"
        fail "gagal mengunduh Caddy" "unduh manual dari https://github.com/caddyserver/caddy/releases lalu jalankan lagi"
    fi
    rm -rf "$tmp"
fi

if [ "$MODE" = "public" ]; then
    mkdir -p "$CADDY_DIR"
    if [ -n "$PUBLIC_DOMAIN" ]; then
        SITE="$PUBLIC_DOMAIN"
        TLS_LINE=""      # Caddy takes the certificate automatically (ACME)
        CA_HINT="sertifikat Let's Encrypt otomatis untuk $PUBLIC_DOMAIN"
    else
        # The proxy must listen on the address the other devices reach: the LAN IP of this machine.
        LAN_IP=$(hostname -I 2>/dev/null | awk '{print $1}')
        SITE="${PUBLIC_HOST:-${LAN_IP:-127.0.0.1}}"
        TLS_LINE="tls internal"   # CA lokal: the phone must trust the root certificate below
        CA_HINT="sertifikat CA lokal (pasang root.crt di perangkat)"
    fi
    cat > "$CADDY_DIR/Caddyfile" <<EOF
{
	admin off
	persist_config off
	auto_https disable_redirects
}

https://$SITE:$PUBLIC_PORT {
	$TLS_LINE
	reverse_proxy 127.0.0.1:$PORT
}
EOF
fi

echo "GPU $GPU · compute $CC · VRAM ${VRAM} MiB · model $(basename "$MODEL") · ctx $CTX"
if [ "$MODE" = "public" ]; then
    echo "mulai engine lokal di http://127.0.0.1:$PORT + proxy TLS di https://$SITE:$PUBLIC_PORT (Ctrl-C untuk berhenti)..."
else
    echo "mulai engine di http://$IP:$PORT (Ctrl-C untuk berhenti)..."
fi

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

if [ "$MODE" = "public" ]; then
    CADDY_PID=""
    XDG_DATA_HOME="$CADDY_DIR" XDG_CONFIG_HOME="$CADDY_DIR/config" \
        "$caddy_bin" run --config "$CADDY_DIR/Caddyfile" --adapter caddyfile \
        --pidfile "$CADDY_DIR/caddy.pid" > "$CADDY_DIR/caddy.log" 2>&1 &
    CADDY_PID=$!
    trap 'kill "$PID" "$CADDY_PID" 2>/dev/null' INT TERM
    CA_CRT="$CADDY_DIR/caddy/pki/authorities/local/root.crt"
    READY=0
    for _ in $(seq 1 60); do
        if [ -n "$PUBLIC_DOMAIN" ]; then
            curl -sf "https://$SITE:$PUBLIC_PORT/health" >/dev/null 2>&1 && { READY=1; break; }
        else
            curl -sf --cacert "$CA_CRT" "https://$SITE:$PUBLIC_PORT/health" >/dev/null 2>&1 && { READY=1; break; }
        fi
        kill -0 "$CADDY_PID" 2>/dev/null || break
        sleep 1
    done
    [ "$READY" = "1" ] ||
        fail "proxy TLS tidak siap dalam 60 s" "baca $CADDY_DIR/caddy.log — port $PUBLIC_PORT mungkin dipakai proses lain"
    cat <<EOF

SIAP — qwen38-engine menerima request lewat TLS.
  WebUI   https://$SITE:$PUBLIC_PORT/
  Admin   https://$SITE:$PUBLIC_PORT/admin
  Setup   https://$SITE:$PUBLIC_PORT/admin?k=$QWEN38_API_KEY   (buka di mesin ini, lalu pindai QR)
  API key      $QWEN38_API_KEY
  Admin key    $QWEN38_ADMIN_KEY
  $CA_HINT
EOF
    if [ -n "$PUBLIC_DOMAIN" ]; then
        echo "  mesin ini: http://127.0.0.1:$PORT"
    else
        echo "  CA root: $CA_CRT"
        echo "  mesin ini: http://127.0.0.1:$PORT"
    fi
    cat <<EOF
  Batas: body $MAX_BODY_MIB MiB · timeout $NET_TIMEOUT_S s · max_tokens $MAX_TOKENS_CAP
  Kunci: $KEYFILE (0600) — jangan dikirim ke mana pun
  Berhenti: Ctrl-C
EOF
else
    cat <<EOF

SIAP — qwen38-engine menerima request.
  WebUI   http://$IP:$PORT/
  Admin   http://$IP:$PORT/admin
  Setup   http://$IP:$PORT/admin?k=$QWEN38_API_KEY   (buka di mesin ini, lalu pindai QR)
  API key      $QWEN38_API_KEY
  Laptop  http://$IP:$PORT  ·  mesin ini: http://127.0.0.1:$PORT
  Berhenti: Ctrl-C
EOF
    echo "  Catatan: http:// tidak terenkripsi. Untuk akses dari luar jaringan: ./start.sh --public"
fi
wait "$PID"
