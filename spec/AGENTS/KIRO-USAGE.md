# How Kiro Was Used in legacy1070qi38

This document answers the Kiroween 2026 submission requirement:
*"Provide a write-up on how Kiro was used. Judges must understand how effectively you used Kiro
to develop your project."*

Principle: only record what was actually done. Features not used are listed clearly at the end.

---

## Summary table

| Kiro feature | Used? | Role in this project |
|---|---|---|
| **Kiro CLI** | ✅ Yes | Primary interface for every session |
| **Steering files** (`.kiro/steering/`) | ✅ Yes | `design.md` — enforces antialgorithm skill on every design task |
| **Hooks** (`.kiro/hooks/`) | ✅ Yes | `spec-validate-on-save.json` (PostFileSave), `auto-allow-workflow.json` (PermissionRequest) |
| **Spec-driven development** | ✅ Yes | `spec/specs/SPEC-NNN-*/` — requirements → design → tasks for every feature |
| **Workflow agents** (`bundled://`) | ✅ Yes | `investigate`, `feature-pipeline`, `goal`, `publish-pr`, `semantic-review-multi-model` |
| **Custom workflow steps** | ✅ Yes | `wf-coder`, `wf-planner`, `wf-design-reviewer`, `wf-code-reviewer`, `wf-pr-submitter` |
| **Skills** | ✅ Yes | `antialgorithm` (vendored MIT, `qwen38-engine/.agents/skills/antialgorithm/`), `brand-design`, `surgical-patch`, `safe-refactor`, `lean-build` |
| **Knowledge base** | ✅ Yes | `spec/` (38+ files) indexed, BM25 search |
| **Live steering** | ✅ Yes | User injected mid-session instructions while workflow steps ran |
| **Web search / web fetch** | ✅ Yes | Verifying model architecture, paper lookup (arXiv) |
| **MCP: Sequential Thinking** | ✅ Yes | GitHub `/kiro` bot uses it before acting |
| **Custom agent profiles** | ✅ Yes | `legacy-bot`, `legacy-bot-noshell` in `~/.kiro/agents/` |
| **Headless mode** | ✅ Yes | `--no-interactive` via `tools/agent/kiro_gh_agent.py` |
| **Property-based testing (PBT)** | ⚠ Partial | 300-case random sweep in `tools/test_legacy.py`, no Hypothesis |
| **Powers / Kiro Crew** | ❌ Not used | — |

---

## 1. Kiro CLI

Every session in this project ran through `kiro-cli chat` on Linux.
Workspace: `/home/user/kiroween-2026/legacy1070qi38`.

Sessions so far (each summarised in §8 below):

| Session ID (prefix) | Date range | Main work |
|---|---|---|
| `sess_1933586b` | 13–28 Nov 2026 | Bootstrap, spec framework, engine research, 18 E-experiments |
| `sess_e36bda6e` | 28 Nov → 4 Dec 2026 (ongoing) | max-tps, branding, client F0–F7, WebUI/admin, landing page, PR reviews |

The second session is the current one; it is still running as of submission.

---

## 2. Steering files

**`.kiro/steering/design.md`** — created 2 Dec 2026, `inclusion: auto`.

Enforces one rule on every session: any design task (logo, landing page, server UI, client UI,
social cards, slides) must go through the `antialgorithm` skill and the `brand-design` skill.
The rule was added after the first branding attempt produced a generic Halloween look (tombstone,
ghost, neon purple). The steering file changed the next run's output: the brand became the GP104
PCB itself (solder mask ground, silkscreen text, only the one lit PCIe x1 lane in bare copper).

```
# Design rule (user decision, 2026-12-02)
Design work in this repo must use the `antialgorithm` skill.
1. Read qwen38-engine/.agents/skills/brand-design/SKILL.md …
2. The brand is fixed in branding/BRAND.md: the GP104 board itself.
```

This file is loaded automatically at the start of every Kiro session in this workspace.

---

## 3. Hooks

### `spec-validate-on-save.json` — PostFileSave
Triggers on every `spec/**.md` save. Runs `python3 tools/legacy.py spec validate`,
which checks link integrity and FR/NFR numbering. Created with Kiro's `createHook` tool.

```json
{
  "trigger": "PostFileSave",
  "matcher": "spec/.*\\.md$",
  "action": { "type": "command", "command": "python3 tools/legacy.py spec validate" }
}
```

### `auto-allow-workflow.json` — PermissionRequest
Created 30 Nov 2026, user request: workflow agents run autonomously without permission prompts.
The companion `auto_allow.py` script reads the pending permission blob and decides:
- **Allow** tool calls that are routine (read, write, search, shell, web).
- **Block** anything irreversible: `git push`, `reset --hard`, `branch -D`, `sudo`, `rm -rf /`,
  `gh pr merge`, `gh release`, `DELETE`/`PUT` API calls.

This hook was essential for the AFK overnight sessions (8–10 hours, no human in the loop):
the max-tps workflow ran 75 benchmark iterations, 32 unit tests and multiple `ninja -j4` builds
without a single permission prompt interrupting it.

---

## 4. Spec-driven development

Every feature started from a spec before code was written.

```
spec/specs/
├── SPEC-000-project-charter.md       ← scope, goals, non-goals
├── SPEC-002-inference-baseline/      ← requirements, design, tasks
│   ├── requirements.md
│   ├── design.md
│   └── tasks.md
├── SPEC-003-memory-manager/
├── SPEC-004-kv-cache-optimizer/
├── SPEC-005-cpu-gpu-offload/
├── SPEC-006-benchmark-suite/
├── SPEC-007-cli-tooling/            ← qwen38-client F0–F7
├── SPEC-008-single-file-executable/
├── RFC-001-quantization-strategy.md
├── RFC-002-cli-tooling.md
├── RFC-003-github-agent-trigger.md
└── RFC-004-embed-format.md
```

Comparison with vibe coding: specs caught two wrong assumptions before any code ran —
(a) the model architecture (initially assumed 52-layer dense; actually 64-layer hybrid
Gated DeltaNet + Attention), (b) PCIe bandwidth (assumed x16 ≈ 12 GB/s; measured x1 ≈ 0.9 GB/s).
Both corrections changed the implementation plan significantly.

---

## 5. Workflow agents

### Overnight max-tps research (30 Nov 2026)
`bundled://goal` with `max_iterations: 50`. The agent ran the benchmark harness, measured,
proposed a change, committed, re-measured, and kept the change only if it beat the baseline.
75 benchmark runs, 20 unit tests, 32 regression checks — all unattended.

Result: decode speed went from 28.02 → 30.35 tok/s (4K), 21.97 → 24.62 (32K),
16.36 → 18.76 (102K). Every improvement is lossless (output tokens identical to reference,
verified with bit-level hash comparison).

### Client F0–F7 (1–3 Dec 2026)
`bundled://feature-pipeline` for each phase: wf-planner read the spec, wf-coder implemented,
wf-code-reviewer reviewed, wf-pr-submitter opened the PR. Six PRs merged in two days:
F0 (workspace/CI), F1 (streaming REPL), F2a (TUI), F2b (tool loop), F3 (context budget),
F4 (skills/MCP), F5 (attachments/markdown), F6 (-p mode), F7 (long-data strategy).

### PR review loop — WebUI / admin (PR #90)
`bundled://semantic-review-multi-model` for the initial review pass. Two independent reviewers
found 5 bugs; the author fixed all 5; re-review confirmed each fix with Playwright + OpenCV.
Final fix (`34d7064`, written in this session) hardened `--api-key auto` against a zeroed key
when `/dev/urandom` is unreadable.

### Landing page (1–3 Dec 2026)
`bundled://investigate` to gather the numbers from `bench/max_tps/RESULTS.md` before writing.
`agent://wf-coder` to write `site/index.html`, five docs pages, `copy.js`, `check_links.py`,
and the GitHub Pages workflow. Deployed to `https://mcpe500.github.io/legacy1070qi38/`.

---

## 6. Skills

### `antialgorithm` (vendored MIT from github.com/mankidev/antialgorithm)
Path: `qwen38-engine/.agents/skills/antialgorithm/`

Used on every design task. The skill's rule: *name the obvious default first ("the default
here is X"), then do not use it.* For this project the defaults were:
- Logo: a Halloween tombstone with ghost and neon glow → replaced with the GP104 PCB.
- Landing page hero: gradient background, three feature cards, centred CTA → replaced with
  a poster-scale three-line statement, amber bars for measured context-length speed.
- PR figures: bar charts and flow boxes → replaced with diagrams shaped like their subject
  (a context window drawn as a filled bar, a time axis drawn as a time axis).

The skill includes `check.py` (SVG contrast and text-size checker), `moves.py` (prevents
reusing the same design move across sessions), `rough.py` (adds hand-drawn jitter to geometry),
and `seed.py` (rolls a random visual starting point). All were used at least once.

### `brand-design` (project-local skill)
Path: `qwen38-engine/.agents/skills/brand-design/SKILL.md`

Wraps `antialgorithm` for this specific project. Enforces the colour palette
(`--mask`, `--mask-cu`, `--silk`, `--gold`, `--amber` for live data only, `--fault` for errors),
the rule that amber appears only on measured live data, and the rule that brand images are
generated from `branding/src/make_brand.py` (not edited manually).

### Built-in skills: `surgical-patch`, `safe-refactor`, `lean-build`
Used by workflow agents for the client and engine work. `surgical-patch` for bug fixes
(e.g., the five PR #90 bugs), `safe-refactor` for client refactors (e.g., renaming
`kiro-client` → `qwen38-client` to remove the Kiro trademark), `lean-build` for new
feature slices that have high overbuilding risk.

---

## 7. Knowledge base

`spec/` is registered as a Fast knowledge base (`legacy1070qi38-spec`, ID `5c4368a0`).
Used in sessions to retrieve requirements and design decisions without re-reading every file.
Example query: "what is the default context size and why was 131072 rejected" → returned
the relevant section of `spec/specs/SPEC-007-cli-tooling/` without the agent reading all 38 files.

---

## 8. Live steering

User sent live steering messages while workflow steps were running (visible in this repo's
session log). Examples:

- *"loop style nggak usah dulu"* — mid-session, redirected the client workflow from a
  self-improving loop to a simpler 2–3 review pass.
- *"pastikan anda menggunakan antialgorithm"* — fired while the landing page agent was writing HTML;
  the step re-read `SKILL.md` and redesigned the hero section.
- *"di PR nya pastikan ada gambar PNG"* — triggered addition of Playwright screenshots to the PR body.
- *"ini harus pake bahasa Inggris"* — changed the entire site language mid-workflow; the agent
  translated all six pages and updated `spec/AGENTS/MASTER.md` with an exception rule.

---

## 9. Web search and web fetch

Used to prevent wrong assumptions from reaching code:

- **Model architecture check** (13 Nov): search revealed Qwen3.8-27B is a 64-layer hybrid
  (16 Gated Attention + 48 Gated DeltaNet), not a standard 52-layer transformer.
  This invalidated the initial memory budget and forced a spec rewrite before any code ran.
- **Paper lookup** (1–2 Dec): fetched arXiv 2610.14224 (Harness²), 2603.28052 (Meta-Harness),
  2609.37725 (CLM) for the self-improvement benchmark design in issue #81.
- **PCIe bandwidth**: search confirmed that x1 ≈ 0.9 GB/s measured bandwidth is the
  bottleneck for the logits copy (1 MB per token), leading to the GPU argmax optimization
  that gave +3.8% decode speed (E-M20).

---

## 10. MCP: Sequential Thinking for the GitHub `/kiro` bot

The official `@modelcontextprotocol/server-sequential-thinking` (v2.1.1) is registered in
the bot agent profile. The agent is required to call it before acting on any GitHub issue.
It decomposes the user's intent into ordered thoughts, then decides whether a PR is needed.

Evidence: PR #16/#17 (issue #13–#15) — the bot loaded the tool, produced a "Pemahaman"
section in its answer, and correctly decided "no PR needed" for a documentation question.

---

## 11. Custom agent + headless mode

`tools/agent/kiro_gh_agent.py` watches GitHub for `/kiro` commands from authorised users.
On trigger: runs `kiro-cli chat --v3 --no-interactive --agent legacy-bot-noshell`.

Two agent profiles (`legacy-bot`, `legacy-bot-noshell`) define:
- Allowed tools: `read`, `write`, `web`, limited `shell`.
- `permissions.rules`: deny writes to `tools/agent`, `.github`, `.kiro`, `.git`;
  deny reads to `~/.ssh`, `~/.config/gh`; writes only inside the worktree.

Tested with real issues (#13–#15): the bot refused to read the `gh` token, refused to
modify `tools/agent/config.json`, and produced correct PR responses.

---

## 12. Property-based testing (partial)

`tools/test_legacy.py` → `BudgetProperties`: 300 random cases (fixed seed) test that
the memory budget estimator is monotone, non-negative, and self-consistent.
No Hypothesis library — the random sweep is hand-written.

---

## Not used

| Feature | Reason |
|---|---|
| **Powers** | No concrete need identified during the submission period. |
| **Kiro Crew** | Single-developer project; workflow agents covered multi-step automation. |
| **Full PBT with Hypothesis** | Added to the plan for the benchmark harness; not completed before deadline. |

---

## Session timeline (key decisions)

| Date | Event | Kiro feature |
|---|---|---|
| 13 Nov | Bootstrap: planning mode, spec framework, roles/phases, AGENTS | Kiro CLI, planning agent |
| 13–14 Nov | Architecture correction (Qwen3.8 hybrid), memory budget rewrite | Web search, spec-driven |
| 14–28 Nov | Engine research: 18 experiments (E1–E18), attention kernel −21% | Workflow agents, overnight |
| 28 Nov | max-tps FEAT-001–005: +8–15% decode, MTP +17%, Rust study | `bundled://goal`, AFK hook |
| 29 Nov | Branding: GP104 PCB logo, theme.css, og-card | Skills (antialgorithm), steering |
| 30 Nov | Evidence release, clean repo, PR #85 merged | Workflow PR submitter |
| 1–3 Dec | Client F0–F7 (qwen38-client): 6 PRs, 7 phases, TUI, tools, MCP | `feature-pipeline` |
| 2 Dec | WebUI/admin PR #90: 5 bugs found by review agents, all fixed + merge | `semantic-review-multi-model` |
| 2–3 Dec | Landing page + docs (site/), GitHub Pages live | `agent://wf-coder`, `bundled://investigate` |
| 3 Dec | issue #81 (CLI spec): vector DB design, TUI/UX, benchmark strategy | Kiro CLI, knowledge base |
| 3–4 Dec | PR #90 final fix (zero-key hardening), merge | `surgical-patch` skill |
| 4 Dec | This document, `.kiro/` committed, submission prep | Kiro CLI |
