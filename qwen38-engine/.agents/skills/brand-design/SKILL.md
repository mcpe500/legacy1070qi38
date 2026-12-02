---
name: brand-design
description: 'Required for every design task in legacy1070qi38: logo, icons, figures for slides or the video, the landing page, the server UI, the WebUI, the Windows client, social cards, posters. Loads the antialgorithm skill and the project brand (branding/BRAND.md, branding/theme.css, branding/src/make_brand.py).'
---

# brand-design (legacy1070qi38)

Rule (user decision, 2026-12-02): **design work in this repo must use the `antialgorithm` skill**
(`../antialgorithm/SKILL.md` and `../antialgorithm/visuals.md`, vendored from github.com/mankidev/antialgorithm).
Benchmark figures that only plot measured numbers follow the SVG rules in `spec/AGENTS/MASTER.md`. Their colours
still come from `branding/theme.css`.

## What counts as design

- Logos, icons, favicons, social cards, posters, slides, and figures for the Kiroween video or presentation.
- Page and screen layouts: the landing page (GitHub Pages), the server UI, `qwen38-engine/webui/`, the Windows client.
- New visual tokens, colours, type or components.

Code identifiers, README structure, commit messages and release notes are not design. The skill says so too.

## Steps

1. Read `../antialgorithm/SKILL.md`. For anything visual, also read `../antialgorithm/visuals.md`.
2. Read `branding/BRAND.md`. The brand is set: the GP104 board itself.
   - Ground: black solder mask.
   - Text: silkscreen stroke font.
   - Primary action: gold.
   - Live data only: amber, the copper of the one lit PCIe x1 lane.
   - Errors: red.

   Work inside these rules. Use antialgorithm for the choices that are still open (layout, composition, copy,
   new elements). Do not apply it to choices BRAND.md already makes.
3. Name the default to yourself first ("the default here is X"), then move away from it using facts of this project.
   Use real facts from the repo, such as the x1 link, GP104-300-A1, ternary weights, 102K context, and measured tok/s.
   Never invent numbers. Take numbers only from result files or `qwen38-engine/bench/max_tps/RESULTS.md`.
4. For interfaces, follow the interface section of `visuals.md`. The page answers the one question the user opens
   it for. The working parts (data, labels, buttons, input fields) stay plain and readable. Use the tokens and
   components in `branding/theme.css`. Add new tokens there, not inline.
5. Generate images from code. Brand assets come from `branding/src/make_brand.py`: change the script, not the
   SVG output, then run `python3 branding/src/make_brand.py`.
6. Before showing any SVG, run `python3 qwen38-engine/.agents/skills/antialgorithm/scripts/check.py <file.svg>`.
   For screens, add `--min-text 0.6`. Then look at the full-size and the 64 px render yourself. Stroked silkscreen
   text is not seen by `check.py`, so check it by eye.
7. Check contrast. Text must reach WCAG AA (4.5:1, or 3:1 for large text). Write the measured ratios in `BRAND.md`
   when you add a colour.
8. After showing the result, record its main move:
   `python3 qwen38-engine/.agents/skills/antialgorithm/scripts/moves.py add "<kind>: <main move in plain words>"`.
   List earlier moves with `moves.py` before you start, and do not repeat the last move by reflex.
9. In the PR, embed PNG renders with permanent (commit SHA) links, as in PR #74. Say what was not checked, for
   example "not opened in a browser".

## Do not

- Bring back the Halloween stock look (tombstone, ghost, moon, bats, purple/orange neon, glow).
- Use amber for anything that is not live and measured.
- Use external fonts, CDNs or a build step for the web pages (`qwen38-engine/AGENTS.md`, `webui-and-parity-bench`).
