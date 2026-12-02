---
inclusion: auto
name: design-antialgorithm
description: Any design task in legacy1070qi38. Covers logo, icon, favicon, social card, poster, slides, figures for the Kiroween video or presentation, landing page, GitHub Pages, server UI, WebUI, Windows client, colours, theme and layout.
---

# Design rule (user decision, 2026-12-02)

Design work in this repo must use the `antialgorithm` skill.

1. Read `qwen38-engine/.agents/skills/brand-design/SKILL.md` and follow its steps. It points to the vendored skill in
   `qwen38-engine/.agents/skills/antialgorithm/` (`SKILL.md`, `visuals.md`, `scripts/`).
2. The brand is fixed in `branding/BRAND.md`: the GP104 board itself.
   - Ground: solder mask.
   - Text: silkscreen.
   - Primary action: gold.
   - Live data only: amber.

   Use the tokens in `branding/theme.css`. Generate brand images from `branding/src/make_brand.py`.
3. Run `python3 qwen38-engine/.agents/skills/antialgorithm/scripts/check.py <file.svg>` on every SVG before you show it,
   and look at the renders yourself.
4. Numbers in designs come only from result files (`qwen38-engine/bench/max_tps/RESULTS.md` and the other result files).

#[[file:qwen38-engine/.agents/skills/brand-design/SKILL.md]]
