#!/usr/bin/env bash
# Verify the environment and report its status (Stage 0).
# No sudo or MCP. Does not run llama-server or write engine source.
# Reads system state, runs probes in a temporary directory, and refreshes docs/ref_pr38_*.
set -o pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)" || exit 2
cd "$ROOT" || exit 2
mkdir -p docs
REPORT="docs/setup-report.md"
TMP="$(mktemp -d)" || exit 2
trap 'rm -rf "$TMP"' EXIT

PASS=0; FAIL=0; WARN=0
ok()   { PASS=$((PASS+1)); printf '  [OK]   %s\n' "$*"; }
bad()  { FAIL=$((FAIL+1)); printf '  [FAIL] %s\n' "$*"; }
warn() { WARN=$((WARN+1)); printf '  [WARN] %s\n' "$*"; }
info() { printf '  [info] %s\n' "$*"; }
sec()  { printf '\n## %s\n' "$*"; }
have() { command -v "$1" >/dev/null 2>&1; }

# Show all output on screen and copy it to the report.
exec > >(tee "$REPORT") 2>&1

printf '# Setup report\n\n'
printf -- '- time (UTC): %s\n' "$(date -u +%FT%TZ)"
printf -- '- workspace: %s\n' "$ROOT"

# ---------------------------------------------------------------- 1. System
sec "1. System and hardware requirements"
info "$(uname -srm)"
info "CPU: $(lscpu | awk -F: '/Model name/{sub(/^ +/,"",$2); print $2; exit}')"
ARCH="$(gcc -march=native -Q --help=target 2>/dev/null | awk '/-march=/{print $2; exit}')"
if [ "$ARCH" = "znver1" ]; then ok "gcc -march=native = znver1 (expected)"; else bad "gcc -march=native = '${ARCH:-empty}'; expected znver1"; fi
if grep -m1 '^flags' /proc/cpuinfo | tr ' ' '\n' | grep -qx avx2; then ok "CPU supports AVX2"; else bad "CPU does not support AVX2"; fi
if grep -m1 '^flags' /proc/cpuinfo | tr ' ' '\n' | grep -qx fma; then ok "CPU supports FMA"; else bad "CPU does not support FMA"; fi

NPHYS="$(lscpu -p=CORE,SOCKET --online | grep -v '^#' | sort -u | wc -l)"
PHYS="$(lscpu -p=CPU,CORE,SOCKET --online | grep -v '^#' | awk -F, '!seen[$2","$3]++{printf "%s%s", (n++?",":""), $1}')"
FIRST4="$(lscpu -p=CPU,CORE,SOCKET --online | grep -v '^#' | awk -F, '$1<=3{print $2","$3}' | sort -u | wc -l)"
info "Physical cores: $NPHYS. One logical CPU per core: $PHYS"
if [ "$FIRST4" -eq 4 ]; then
  ok "taskset -c 0-3 selects four distinct physical cores"
else
  warn "taskset -c 0-3 selects only $FIRST4 physical cores. Use: taskset -c $PHYS"
fi

# ---------------------------------------------------------------- 2. Memory
sec "2. Memory"
MEM_TOTAL="$(free -m | awk '/^Mem:/{print $2}')"
MEM_AVAIL="$(free -m | awk '/^Mem:/{print $7}')"
info "RAM: ${MEM_TOTAL} MiB total, ${MEM_AVAIL} MiB available. Project limit: 14.2 GB (13.2 GiB)."
if [ "${MEM_TOTAL:-0}" -ge 15000 ]; then ok "Total RAM matches the 16 GB DDR4 target"; else bad "Total RAM is ${MEM_TOTAL} MiB, below 15000 MiB"; fi
swapon --show=NAME,SIZE,USED --noheadings 2>/dev/null | sed 's/^/  [info] swap: /'
ML="$(ulimit -l)"
if [ "$ML" = "unlimited" ]; then
  ok "memlock is unlimited"
else
  GIB="$(awk -v k="$ML" 'BEGIN{printf "%.2f", k/1048576}')"
  warn "memlock is limited to ${ML} KiB (${GIB} GiB). Locking the whole model requires a higher limit."
fi
info "vm.swappiness = $(cat /proc/sys/vm/swappiness 2>/dev/null)"

# ---------------------------------------------------------------- 3. GPU
sec "3. GPU"
if have nvidia-smi; then
  GPU_LINE="$(nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv,noheader 2>/dev/null | head -1)"
  if [ -n "$GPU_LINE" ]; then
    info "GPU: $GPU_LINE"
    case "$GPU_LINE" in *"1070 Ti"*) ok "GTX 1070 Ti detected";; *) bad "GPU is not a GTX 1070 Ti";; esac
    case "$GPU_LINE" in *", 6.1,"*) ok "compute capability 6.1 (sm_61)";; *) bad "Compute capability is not 6.1";; esac
  else
    bad "nvidia-smi could not query the GPU"
  fi
  APPS="$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null)"
  if [ -z "$APPS" ]; then
    ok "No active GPU compute processes"
  else
    warn "GPU compute is active. Wait for these processes before starting the engine:"
    printf '%s\n' "$APPS" | sed 's/^/        /'
  fi
else
  bad "nvidia-smi not found"
fi
if pgrep -x llama-server >/dev/null 2>&1; then
  warn "llama-server is running (PID $(pgrep -x llama-server | head -1)). Do not start both engines together."
else
  ok "llama-server is not running"
fi

# ---------------------------------------------------------------- 4. Toolchain CUDA
sec "4. CUDA toolchain and sm_61"
if have nvcc; then
  NVCC_VER="$(nvcc --version | grep -o 'release [0-9.]*' | awk '{print $2}')"
  ok "nvcc $NVCC_VER ($(command -v nvcc))"
  case "$NVCC_VER" in
    12.*) ok "CUDA 12.x accepts -arch=sm_61";;
    1[3-9].*) bad "CUDA $NVCC_VER may not support sm_61. Check the release notes.";;
    *) warn "Unrecognized CUDA version: $NVCC_VER";;
  esac
  mkdir -p "$TMP/cuda" || exit 2
  cat > "$TMP/cuda/dp4a.cu" <<'EOF'
// Toolchain probe: __dp4a should emit IDP.4A on sm_61.
__global__ void probe_dp4a(const int* a, const int* b, int* c) {
    int i = threadIdx.x;
    c[i] = __dp4a(a[i], b[i], c[i]);
}
EOF
  cat > "$TMP/cuda/hfma2.cu" <<'EOF'
// Negative control: __hfma2 should emit HFMA2 on sm_61.
#include <cuda_fp16.h>
__global__ void probe_hfma2(const __half2* a, const __half2* b, __half2* c) {
    int i = threadIdx.x;
    c[i] = __hfma2(a[i], b[i], c[i]);
}
EOF
  if (cd "$TMP/cuda" && nvcc -arch=sm_61 -cubin -O3 -o dp4a.cubin dp4a.cu 2> dp4a.err && nvcc -arch=sm_61 -cubin -O3 -o hfma2.cubin hfma2.cu 2> hfma2.err); then
    ok "nvcc -arch=sm_61 -cubin compiled both probes"
    N_DP="$(cuobjdump -sass "$TMP/cuda/dp4a.cubin" 2>/dev/null | grep -c 'IDP\.4A')"
    N_HF="$(cuobjdump -sass "$TMP/cuda/hfma2.cubin" 2>/dev/null | grep -c 'HFMA2')"
    if [ "$N_DP" -gt 0 ]; then ok "Positive control: found $N_DP IDP.4A instructions for __dp4a"; else bad "No IDP.4A instruction found for __dp4a"; fi
    if [ "$N_HF" -gt 0 ]; then ok "Negative control: found $N_HF HFMA2 instructions for __hfma2"; else bad "HFMA2 was missing from the negative control; the SASS check is unreliable"; fi
  else
    bad "nvcc -arch=sm_61 failed: $(head -c 240 "$TMP/cuda/dp4a.err" "$TMP/cuda/hfma2.err" 2>/dev/null | tr '\n' ' ')"
  fi
else
  bad "nvcc not found"
fi
for t in cuobjdump nvdisasm ncu; do
  if have "$t"; then ok "$t: $(command -v "$t")"; else bad "$t not found on PATH"; fi
done

# ---------------------------------------------------------------- 5. Compiler and build
sec "5. Compiler and build tools"
cat > "$TMP/avx.cpp" <<'EOF'
// Toolchain probe: 256-bit FMA should emit vfmadd with ymm registers.
#include <immintrin.h>
extern "C" void probe_fma8(const float* x, const float* y, float* z) {
    _mm256_storeu_ps(z, _mm256_fmadd_ps(_mm256_loadu_ps(x), _mm256_loadu_ps(y), _mm256_loadu_ps(z)));
}
EOF
check_cxx() {
  local cc="$1" tag
  tag="$(echo "$cc" | tr -d '+')"
  if "$cc" -O3 -march=znver1 -mavx2 -mfma -c "$TMP/avx.cpp" -o "$TMP/avx-$tag.o" 2> "$TMP/$tag.err"; then
    local nf ny
    nf="$(objdump -d "$TMP/avx-$tag.o" | grep -c 'vfmadd')"
    ny="$(objdump -d "$TMP/avx-$tag.o" | grep -c 'ymm')"
    if [ "$nf" -gt 0 ] && [ "$ny" -gt 0 ]; then
      ok "$cc -O3 -march=znver1 -mavx2 -mfma: vfmadd x$nf, register ymm x$ny"
    else
      bad "$cc: object file does not contain vfmadd or ymm"
    fi
  else
    bad "$cc failed: $(head -c 200 "$TMP/$tag.err" | tr '\n' ' ')"
  fi
}
if have g++; then ok "g++ $(g++ -dumpversion) ($(command -v g++))"; check_cxx g++; else bad "g++ not found"; fi
if have clang++; then check_cxx clang++; else warn "clang++ is optional. The build uses g++."; fi
if have cmake; then ok "cmake $(cmake --version | head -1 | awk '{print $3}')"; else bad "cmake not found"; fi
if have ninja; then ok "ninja $(ninja --version). Build with ninja -j4."; else bad "ninja not found"; fi
ok "python3 $(python3 --version 2>&1 | awk '{print $2}')"

# ---------------------------------------------------------------- 6. Supporting tools
sec "6. Supporting CLI tools and headless browser"
check_tool() {
  local t="$1" level="$2" hint="$3"
  if have "$t"; then
    ok "$t: $(command -v "$t")"
  elif [ "$level" = req ]; then
    bad "$t not found. $hint"
  else
    warn "$t not found. $hint"
  fi
}
check_tool taskset req "Install the util-linux package."
if [ -x /usr/bin/time ]; then ok "/usr/bin/time (GNU time) is available"; else warn "/usr/bin/time not found. Install it with: sudo apt install time"; fi
check_tool jq req "sudo apt install jq"
check_tool curl req "sudo apt install curl"
check_tool gh req "https://cli.github.com"
check_tool git req "sudo apt install git"
check_tool hyperfine opt "Required for Stage 5. Install with sudo apt install hyperfine or place the official binary in ~/.local/bin."
check_tool rg opt "Used for search. Install with sudo apt install ripgrep."
check_tool node opt "Required for Playwright. Install Node LTS via nvm or the official package."
check_tool npx opt "Included with Node. Use npx to run Playwright once Node is installed."
HB=""
for b in chromium chromium-browser google-chrome; do have "$b" && HB="$b" && break; done
if [ -n "$HB" ]; then ok "headless browser: $HB"; else warn "Chromium or Chrome not found. Use Playwright after installing Node, or install Chromium."; fi

# ---------------------------------------------------------------- 7. PR #38 reference
sec "7. PR #38 reference (iso3 + MTP)"
PLACEHOLDER_HEAD="# PLACEHOLDER"
write_placeholder() {
  cat > "$1" <<EOF
$PLACEHOLDER_HEAD: reference unavailable

Reason: $2

Download the reference when gh is authenticated and online:

    gh pr view 38 --repo mcpe500/legacy1070qi38 > docs/ref_pr38_summary.md
    gh pr diff 38 --repo mcpe500/legacy1070qi38 > docs/ref_pr38_iso3_mtp.diff

Replace this placeholder before using it as an implementation reference.
EOF
}
is_real() { [ -s "$1" ] && ! head -1 "$1" | grep -q "^$PLACEHOLDER_HEAD"; }

if have gh && gh auth status >/dev/null 2>&1; then
  ok "gh login: $(gh api user -q .login 2>/dev/null)"
  # Some gh versions fail because PR View queries Projects (classic).
  # Fall back to the JSON fields we need.
  if gh pr view 38 --repo mcpe500/legacy1070qi38 > "$TMP/summary.md" 2> "$TMP/view.err" && [ -s "$TMP/summary.md" ]; then
    mv "$TMP/summary.md" docs/ref_pr38_summary.md
    ok "docs/ref_pr38_summary.md: gh pr view succeeded"
  elif gh pr view 38 --repo mcpe500/legacy1070qi38 --json number,title,state,mergedAt,headRefName,baseRefName,url,body > "$TMP/pr.json" 2>/dev/null; then
    python3 - "$TMP/pr.json" > docs/ref_pr38_summary.md <<'PY'
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
print(f"# PR #{d['number']}: {d['title']}\n")
print(f"- state: {d['state']}")
print(f"- merged: {d.get('mergedAt')}")
print(f"- head: {d['headRefName']}")
print(f"- base: {d['baseRefName']}")
print(f"- url: {d['url']}\n")
print("## Body\n")
print(d.get('body') or '')
PY
    warn "gh pr view failed (Projects classic GraphQL field). Wrote the summary from gh pr view --json."
  else
    if is_real docs/ref_pr38_summary.md; then
      warn "Could not fetch the PR #38 summary. Using the existing local copy."
    else
      write_placeholder docs/ref_pr38_summary.md "gh pr view failed"
      warn "Could not fetch the PR #38 summary. Wrote a placeholder."
    fi
  fi
  if gh pr diff 38 --repo mcpe500/legacy1070qi38 > "$TMP/diff.patch" 2> "$TMP/diff.err" && [ -s "$TMP/diff.patch" ]; then
    mv "$TMP/diff.patch" docs/ref_pr38_iso3_mtp.diff
    ok "docs/ref_pr38_iso3_mtp.diff: $(wc -l < docs/ref_pr38_iso3_mtp.diff) lines"
  else
    if is_real docs/ref_pr38_iso3_mtp.diff; then
      warn "Could not fetch the PR #38 diff. Using the existing local copy."
    else
      write_placeholder docs/ref_pr38_iso3_mtp.diff "gh pr diff failed: $(head -c 160 "$TMP/diff.err" | tr '\n' ' ')"
      warn "Could not fetch the PR #38 diff. Wrote a placeholder."
    fi
  fi
else
  warn "gh is not authenticated or is offline. Writing placeholders if needed."
  is_real docs/ref_pr38_summary.md || write_placeholder docs/ref_pr38_summary.md "gh not authenticated or offline"
  is_real docs/ref_pr38_iso3_mtp.diff || write_placeholder docs/ref_pr38_iso3_mtp.diff "gh not authenticated or offline"
fi
if is_real docs/ref_pr38_iso3_mtp.diff; then
  N_ISO="$(grep -c 'GGML_TYPE_ISO3_0' docs/ref_pr38_iso3_mtp.diff)"
  if [ "$N_ISO" -gt 0 ]; then ok "PR #38 diff contains GGML_TYPE_ISO3_0 ($N_ISO matches)"; else bad "PR #38 diff does not contain GGML_TYPE_ISO3_0"; fi
  info "PR #38 status: $(gh pr view 38 --repo mcpe500/legacy1070qi38 --json state,mergedAt -q '.state + " merged=" + (.mergedAt // "-")' 2>/dev/null || echo unknown)"
else
  bad "PR #38 reference is unavailable (placeholder). See the warnings above."
fi

# ---------------------------------------------------------------- 8. Workspace policy
sec "8. Workspace policy: no MCP or engine code during setup"
if [ -e .mcp.json ] || [ -e .kiro/settings/mcp.json ]; then
  bad "This workspace should not contain an MCP configuration."
else
  ok "No MCP configuration found in this workspace"
fi
ENG="$(find src -type f \( -name '*.c' -o -name '*.cc' -o -name '*.cpp' -o -name '*.cu' -o -name '*.cuh' -o -name '*.h' -o -name '*.hpp' \) 2>/dev/null | wc -l)"
if [ "$ENG" -eq 0 ]; then ok "src/ contains no source files (scaffold stage)"; else warn "src/ contains $ENG source files; this check expects the scaffold stage"; fi

# ---------------------------------------------------------------- 9. Skills and symlinks
sec "9. Skills and symlinks"
SK_OK=0
for f in .agents/skills/*/SKILL.md; do
  [ -f "$f" ] || continue
  if python3 - "$f" <<'PY'
import re, sys
path = sys.argv[1]
text = open(path, encoding="utf-8").read()
m = re.match(r"^---\n(.*?)\n---\n", text, re.S)
if not m:
    sys.exit(1)
fm = m.group(1)
try:
    import yaml
    meta = yaml.safe_load(fm)
except ImportError:
    meta = {}
    for key in ("name", "description"):
        hit = re.search(r"^" + key + r":\s*(.+)$", fm, re.M)
        if hit:
            meta[key] = hit.group(1).strip().strip('"')
except Exception:
    sys.exit(2)
if not isinstance(meta, dict) or not meta.get("name") or not meta.get("description"):
    sys.exit(3)
folder = path.split("/")[-2]
if str(meta["name"]).strip() != folder:
    sys.exit(4)
PY
  then
    ok "$f: front matter has a valid name and description"
    SK_OK=$((SK_OK+1))
  else
    bad "$f: invalid front matter (Python exit codes: 1 missing front matter, 2 invalid YAML, 3 missing fields, 4 name does not match the directory)"
  fi
done
if [ "$SK_OK" -eq 5 ]; then ok "5 of 5 SKILL.md files are valid"; else bad "Expected 5 valid SKILL.md files, found $SK_OK"; fi
check_link() {
  if [ -L "$1" ] && [ "$(readlink "$1")" = "$2" ] && [ -e "$1" ]; then
    ok "$1 -> $2"
  else
    bad "$1 must be a relative symlink to $2"
  fi
}
check_link .opencode/skills ../.agents/skills
check_link .claude/skills ../.agents/skills
check_link CLAUDE.md AGENTS.md

# ---------------------------------------------------------------- 10. Model and executables
sec "10. Model and executables (Stage 1)"
GGUF="$HOME/models/27b/Qwen3.8-27B-UD-Q4_K_M.gguf"
if [ -s "$GGUF" ]; then ok "27B model: $GGUF ($(du -h "$GGUF" | cut -f1))"; else bad "27B model not found at $GGUF"; fi
for f in "$HOME"/models/27b/Qwen3.8-27B-*.gguf; do
  [ -s "$f" ] && info "Local variant: $(basename "$f") ($(du -h "$f" | cut -f1))"
done
LB="$HOME/llama.cpp/build-iso3/bin"
for b in llama-server llama-bench llama-perplexity; do
  if [ -x "$LB/$b" ]; then ok "$LB/$b"; else warn "$b not found in $LB"; fi
done
SUB="$HOME/kiroween-2026/legacy1070qi38/engine/llama.cpp"
if [ -d "$SUB" ]; then info "Legacy engine/llama.cpp submodule: $(git -C "$SUB" rev-parse --short HEAD 2>/dev/null)"; else warn "Legacy engine/llama.cpp submodule not found"; fi

# ---------------------------------------------------------------- Summary
sec "Summary"
printf '  OK=%d  WARN=%d  FAIL=%d\n' "$PASS" "$WARN" "$FAIL"
printf '  report: %s\n' "$REPORT"
[ "$FAIL" -eq 0 ]
