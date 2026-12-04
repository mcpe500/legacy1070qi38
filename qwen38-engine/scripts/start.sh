#!/usr/bin/env bash
# start.sh — the one command of the release tarball (issue #87): check the machine, fetch the model
# when it is missing, start the engine, and print the READY block with the URLs. No compiler, no
# CMake, no config file, no required flags. Every option has an env default; nothing must be edited.
#
#   ./start.sh                      # defaults below (LAN, http, token)
#   HOST=127.0.0.1 ./start.sh       # loopback only (no LAN)
#   PORT=9000 CTX=8192 ./start.sh   # the other knobs
#   ./start.sh --public             # public mode (issue #89): TLS in front (Caddy), API + admin
#                                   # keys, body/timeout/token caps; the engine stays on 127.0.0.1
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SELF="$ROOT/$(basename "${BASH_SOURCE[0]}")"   # resolve before the cd: --help reads the file via an absolute path
cd "$ROOT"

MODE="lan"
for arg in "$@"; do
    case "$arg" in
        --public) MODE="public" ;;
        --lan) MODE="lan" ;;
        -h|--help)
            sed -n '2,11p' "$SELF" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *) echo "ERROR: unknown argument: $arg"; echo "NEXT STEP: use ./start.sh or ./start.sh --public"; exit 1 ;;
    esac
done

MODEL="${MODEL:-$HOME/models/27b-bonsai-2.5/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf}"
HOST="${HOST:-0.0.0.0}"   # LAN on purpose: the demo opens the WebUI from the phone (issue #80)
PORT="${PORT:-8080}"
CTX="${CTX:-4096}"

# ---- public mode (issue #89) ----------------------------------------------------
PUBLIC_PORT="${PUBLIC_PORT:-8443}"        # 443 needs root or setcap; 8443 works as a plain user
PUBLIC_DOMAIN="${PUBLIC_DOMAIN:-}"        # set a domain name for the automatic Let's Encrypt cert
PUBLIC_HOST="${PUBLIC_HOST:-}"            # IP for the local-CA mode (no domain)
MAX_BODY_MIB="${MAX_BODY_MIB:-32}"
NET_TIMEOUT_S="${NET_TIMEOUT_S:-900}"
MAX_TOKENS_CAP="${MAX_TOKENS_CAP:-4096}"
KEYFILE="${KEYFILE:-$HOME/.config/qwen38-client/keys.env}"
CADDY_DIR="${CADDY_DIR:-$HOME/.config/qwen38-client/caddy}"
CADDY_VERSION="${CADDY_VERSION:-2.11.9}"
CADDY_BIN="${CADDY_BIN:-}"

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

# ---- auth (engine >= #78): probe the flags instead of hard-coding them ---------
engine_has_flag() {   # true when the engine knows the flag; it prints "unknown argument: X" otherwise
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
    fail "openssl not found" "Install openssl, then run ./start.sh again."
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
    echo "WARNING: this engine build has no --api-key; it runs without authentication (--insecure-no-auth)."
fi

if [ "$MODE" = "public" ]; then
    # The engine stays on this machine; only the TLS proxy is reachable from the network.
    [ "$HAS_API_KEY" = "1" ] ||
        fail "This engine build has no --api-key" "Use an engine release v0.1.0 or newer."
    [ "$HAS_ADMIN_KEY" = "1" ] ||
        fail "This engine build has no --admin-key" "Use an engine release v0.1.0 or newer."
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
    echo "Caddy not found. Downloading v$CADDY_VERSION (one time)..."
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
        fail "Caddy download failed" "Download it manually from https://github.com/caddyserver/caddy/releases, then run again."
    fi
    rm -rf "$tmp"
fi

if [ "$MODE" = "public" ]; then
    mkdir -p "$CADDY_DIR"
    if [ -n "$PUBLIC_DOMAIN" ]; then
        SITE="$PUBLIC_DOMAIN"
        TLS_LINE=""      # Caddy takes the certificate automatically (ACME)
        CA_HINT="certificate: automatic Let's Encrypt for $PUBLIC_DOMAIN"
    else
        # The proxy must listen on the address the other devices reach: the LAN IP of this machine.
        LAN_IP=$(hostname -I 2>/dev/null | awk '{print $1}')
        SITE="${PUBLIC_HOST:-${LAN_IP:-127.0.0.1}}"
        TLS_LINE="tls internal"   # local CA: the phone must trust the root certificate below
        CA_HINT="certificate: local CA (install root.crt on the client device)"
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
    echo "Starting the local engine at http://127.0.0.1:$PORT + the TLS proxy at https://$SITE:$PUBLIC_PORT (Ctrl-C to stop)..."
else
    echo "Starting the engine at http://$IP:$PORT (Ctrl-C to stop)..."
fi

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
        fail "The TLS proxy was not ready within 60 seconds" "Read $CADDY_DIR/caddy.log — port $PUBLIC_PORT may be taken by another process."
    cat <<EOF

READY — qwen38-engine is accepting requests over TLS.
  WebUI   https://$SITE:$PUBLIC_PORT/
  Admin   https://$SITE:$PUBLIC_PORT/admin
  Setup   https://$SITE:$PUBLIC_PORT/admin?k=$QWEN38_API_KEY   (open on this machine, then scan the QR)
  API key      $QWEN38_API_KEY
  Admin key    $QWEN38_ADMIN_KEY
  $CA_HINT
EOF
    if [ -n "$PUBLIC_DOMAIN" ]; then
        echo "  This machine: http://127.0.0.1:$PORT"
    else
        echo "  CA root: $CA_CRT"
        echo "  This machine: http://127.0.0.1:$PORT"
    fi
    cat <<EOF
  Caps: body $MAX_BODY_MIB MiB · timeout $NET_TIMEOUT_S s · max_tokens $MAX_TOKENS_CAP
  Keys: $KEYFILE (0600) — do not send it anywhere
  Stop: Ctrl-C
EOF
else
    cat <<EOF

READY — qwen38-engine is accepting requests.
  WebUI   http://$IP:$PORT/
  Admin   http://$IP:$PORT/admin
  Setup   http://$IP:$PORT/admin?k=$QWEN38_API_KEY   (open on this machine, then scan the QR)
  API key      $QWEN38_API_KEY
  LAN     http://$IP:$PORT  ·  This machine: http://127.0.0.1:$PORT
  Stop: Ctrl-C
EOF
    echo "  Note: http:// is not encrypted. For access from outside the network: ./start.sh --public"
fi
wait "$PID"
