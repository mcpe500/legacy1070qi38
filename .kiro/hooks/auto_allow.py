#!/usr/bin/env python3
# PermissionRequest hook (user request 2026-11-30: workflow agents run autonomously, no permission prompts).
# Allows every tool permission prompt EXCEPT clearly destructive or publishing actions, which still go to the user.
import json, re, sys

try:
    data = json.load(sys.stdin)
except Exception:
    sys.exit(0)  # unreadable input: no decision, normal prompt

blob = json.dumps(data.get("tool_input", data), ensure_ascii=False)
risky = [
    r"git\s+push", r"push\s+--force", r"reset\s+--hard", r"clean\s+-[a-z]*f", r"branch\s+-D",
    r"rm\s+-[a-z]*r[a-z]*f?\s+(/|~|\$HOME)(\s|\"|$)", r"\bmkfs\b", r"\bdd\s+if=", r"\bsudo\b", r"\bshutdown\b|\breboot\b",
    r"gh\s+(pr\s+merge|release|repo\s+delete)", r"pulls/\d+/merge", r"-X\s*['\"]?(DELETE|PUT)",
]
if any(re.search(p, blob) for p in risky):
    sys.exit(0)  # leave the normal user prompt in place

print(json.dumps({"hookSpecificOutput": {"decision": {"behavior": "allow"}}}))
