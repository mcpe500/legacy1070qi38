#!/usr/bin/env bash
# Downloads the GGUF models used by qwen38-engine into ~/models (resumable, curl only, no Hugging Face CLI needed) and verifies them.
#
#   scripts/get_models.sh                 # Ternary Bonsai 2.5 27B PTQ1_0 (5.99 GB) - the model of the current results
#   scripts/get_models.sh bonsai25-mtp    # Bonsai 2.5 with its own MTP head (blk.64), 6.23 GB
#   scripts/get_models.sh bonsai2         # Ternary Bonsai 2 27B PTQ1_0 (5.95 GB) and Q2_0 (7.63 GB)
#   scripts/get_models.sh qwen            # Qwen3.8-27B UD-Q4_K_M (16.56 GB), the hybrid CPU/GPU reference model
#   scripts/get_models.sh all
#
# Env: MODELS (default ~/models), HF_TOKEN (sent as a bearer token when set, for gated or rate-limited downloads).
# Every file is checked against its size; files with a published LFS sha256 are also hashed (prints OK / MISMATCH).
set -u
MODELS="${MODELS:-$HOME/models}"
HF="https://huggingface.co"
fail=0

fetch() {   # fetch REPO FILE DIR SIZE [SHA256]
  local repo="$1" file="$2" dir="$3" size="$4" sha="${5:-}" out
  out="$dir/$file"
  mkdir -p "$dir"
  if [ -s "$out" ] && [ "$(stat -c %s "$out")" = "$size" ]; then
    echo "have   $out"
  else
    echo "fetch  $repo/$file -> $out ($size bytes)"
    local auth=()
    [ -n "${HF_TOKEN:-}" ] && auth=(-H "Authorization: Bearer $HF_TOKEN")
    local try
    for try in 1 2 3 4 5 6 7 8; do
      curl -fL --retry 3 -C - "${auth[@]}" -o "$out" "$HF/$repo/resolve/main/$file" && break
      echo "  retry $try in 10 s"; sleep 10
    done
  fi
  local got; got=$(stat -c %s "$out" 2>/dev/null || echo 0)
  if [ "$got" != "$size" ]; then echo "SIZE MISMATCH $out: $got != $size"; fail=1; return; fi
  if [ -n "$sha" ]; then
    if [ -f "$out.sha256ok" ] && grep -q "^$sha " "$out.sha256ok" && [ "$out.sha256ok" -nt "$out" ]; then echo "OK     $file (sha256 checked before)"; return; fi
    echo "sha256 $file ..."
    local h; h=$(sha256sum "$out" | cut -d' ' -f1)
    if [ "$h" = "$sha" ]; then echo "$h $(date +%s)" > "$out.sha256ok"; echo "OK     $file"; else echo "MISMATCH $file: $h"; fail=1; fi
  else
    echo "OK     $file (size; no published sha256 recorded here)"
  fi
}

want="${1:-bonsai25}"
case "$want" in bonsai25|bonsai25-mtp|bonsai2|qwen|all) ;; *) echo "unknown set '$want' (bonsai25, bonsai25-mtp, bonsai2, qwen, all)"; exit 2 ;; esac
if [ "$want" = bonsai25 ] || [ "$want" = all ]; then
  fetch prism-ml/Ternary-Bonsai-2.5-27B-GGUF Ternary-Bonsai-2.5-27B-PTQ1_0.gguf "$MODELS/27b-bonsai-2.5" 5993834848 \
        929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe
fi
if [ "$want" = bonsai25-mtp ] || [ "$want" = all ]; then
  fetch prism-ml/Ternary-Bonsai-2.5-27B-GGUF Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf "$MODELS/27b-bonsai-2.5" 6232818944 \
        e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431
fi
if [ "$want" = bonsai2 ] || [ "$want" = all ]; then
  fetch prism-ml/Ternary-Bonsai-2-27B-gguf Ternary-Bonsai-2-27B-PTQ1_0.gguf "$MODELS/27b-bonsai" 5946648928
  fetch prism-ml/Ternary-Bonsai-2-27B-gguf Ternary-Bonsai-2-27B-Q2_0.gguf "$MODELS/27b-bonsai" 7626008928
fi
if [ "$want" = qwen ] || [ "$want" = all ]; then
  fetch unsloth/Qwen3.8-27B-GGUF Qwen3.8-27B-UD-Q4_K_M.gguf "$MODELS/27b" 16564259744
fi
[ "$fail" = 0 ] && echo "all requested models present" || { echo "some downloads failed (see above)"; exit 1; }
