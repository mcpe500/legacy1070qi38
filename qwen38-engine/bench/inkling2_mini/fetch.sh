#!/usr/bin/env bash
# Download Inkling 2 Mini GGUF files pinned in manifest.tsv into $MODELS (default ~/models/inkling2-mini).
# Resumable (curl -C -), checks size and sha256 (= Hugging Face LFS oid).
# Usage: bench/inkling2_mini/fetch.sh <file-regex>   e.g. fetch.sh 'UD-Q2_K_XL|dspark'
set -u
here="$(cd "$(dirname "$0")" && pwd)"
MODELS="${MODELS:-$HOME/models/inkling2-mini}"
filter="${1:?give a file regex, e.g. UD-IQ3_XXS}"
mkdir -p "$MODELS"
tail -n +2 "$here/manifest.tsv" | grep -E -- "$filter" | while IFS=$'\t' read -r repo rev file bytes sha; do
  out="$MODELS/$file"
  if [ -f "$out.sha256ok" ] && [ "$(stat -c %s "$out")" = "$bytes" ]; then echo "ok (cached) $file"; continue; fi
  echo "get $file ($bytes B) from $repo@${rev:0:8}"
  curl -fsSL --retry 10 --retry-delay 10 -C - -o "$out" "https://huggingface.co/$repo/resolve/$rev/$file" || { echo "FAIL download $file"; exit 1; }
  [ "$(stat -c %s "$out")" = "$bytes" ] || { echo "FAIL size $file"; exit 1; }
  echo "$sha  $out" | sha256sum -c --quiet - && touch "$out.sha256ok" && echo "ok $file" || { echo "FAIL sha256 $file"; exit 1; }
done
