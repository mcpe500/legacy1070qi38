#!/usr/bin/env bash
# Copies the brand files the pages use from branding/ into site/assets/ (single source of truth stays in branding/).
# CI runs this before the link check and before the Pages upload; run it locally before opening site/index.html.
set -eu
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$ROOT/site/assets"
for f in theme.css logo.svg logo-mark.svg favicon.svg og-card.png; do cp "$ROOT/branding/$f" "$ROOT/site/assets/$f"; done
