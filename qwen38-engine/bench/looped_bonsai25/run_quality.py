#!/usr/bin/env python3
"""Quality/efficiency of the looped Bonsai 2.5 engine on AIME-2024 problems 1..18 (HuggingFaceH4/aime_2024, first 18 rows).

Why AIME and not the card's Hard-18: eval_hard18_and_bonsai.py only holds indices into LiveCodeBench v6 / HumanEval+ / GPQA Diamond /
AIME 2025 files plus graders in other scripts of the repo (and a code sandbox), none of which is public in that file.
Fallback chosen by the plan: AIME 2024, first 18, integer answers, graded by the last \\boxed{...} integer.

For each configuration (passes T, omega) the script starts the engine in --server mode (T is fixed per process), sends the 18 problems
in the same order with temperature 0, seed 42, the same prompt and the same token cap (4096 by default), and records answer tokens, correct/incorrect,
wall seconds. Output: results/quality_<name>.json (per problem rows + summary).
Usage: run_quality.py NAME PASSES [--omega W] [--ref prev|first] [--max-tokens N] [--limit K] [--no-think] [--no-mtp] [--effort low|medium|xhigh]
Thinking is on with reasoning effort low by default (at xhigh 3 of the first 4 problems hit the 4096 cap at T=1), so the cap
is a real budget and not a truncation lottery. (the card evaluates with <think>), MTP drafts (Bonsai head, adaptive) only speed it up.
"""
import argparse, json, os, re, subprocess, sys, time, urllib.request, urllib.error

here = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.environ.get("ENGINE", os.path.join(here, "../../build/qwen38-engine"))
MODEL = os.environ.get("MODEL", os.path.expanduser("~/models/27b-bonsai-2.5/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf"))
PORT = int(os.environ.get("QPORT", "18088"))
HEAD = os.environ.get("B25HEAD", os.path.expanduser("~/kiro-tmp/bonsai25/b25_head_blk64.gguf"))


def gpu_busy():
    o = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    p = subprocess.run(["pgrep", "-x", "llama-server"], capture_output=True, text=True).stdout.strip()
    return bool(o or p)


def last_boxed(text):
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    j, depth = i + 7, 1
    while j < len(text) and depth:
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        j += 1
    return text[i + 7:j - 1] if depth == 0 else None


def parse_int(s):
    if s is None:
        return None
    m = re.findall(r"-?\d+", s.replace(",", "").replace("\\!", ""))
    return int(m[-1]) if m else None


def post(path, body, timeout=3600):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name"); ap.add_argument("passes", type=int)
    ap.add_argument("--omega", type=float, default=0.0); ap.add_argument("--ref", default="prev")
    ap.add_argument("--max-tokens", type=int, default=4096); ap.add_argument("--limit", type=int, default=18)
    ap.add_argument("--no-think", action="store_true")
    ap.add_argument("--no-mtp", action="store_true")
    ap.add_argument("--effort", default="low", choices=["low", "medium", "xhigh"])
    a = ap.parse_args()
    probs_path = os.path.join(here, "aime2024_first18.jsonl")   # local cache, not committed (problem texts stay on the Hub)
    if not os.path.exists(probs_path):
        import pandas as pd
        from huggingface_hub import hf_hub_download
        pq = hf_hub_download("HuggingFaceH4/aime_2024", "data/train-00000-of-00001.parquet", repo_type="dataset")
        pd.read_parquet(pq).head(18).to_json(probs_path, orient="records", lines=True)
    probs = [json.loads(l) for l in open(probs_path)][:a.limit]
    if gpu_busy():
        print("GPU busy, stop"); return 3
    cmd = ["taskset", "-c", "0-3", ENGINE, "-m", MODEL, "--gpu-layers", "auto", "--ctx", "8192", "--server", "--port", str(PORT),
           "--loop-passes", str(a.passes)]
    if not a.no_mtp:   # MTP is lossless inside one engine (loop_invariants_test gen): it only shortens the wall time
        cmd += ["--mtp-gguf", HEAD]
    if a.passes > 1:
        cmd += ["--loop-adapter", "v3.1"]
        if a.omega:
            cmd += ["--loop-cd-omega", str(a.omega), "--loop-cd-ref", a.ref]
    out = os.path.join(here, "results"); os.makedirs(out, exist_ok=True)
    log = open(os.path.join(out, f"quality_{a.name}.err"), "w")
    open(os.path.join(out, f"quality_{a.name}.cmd"), "w").write(" ".join(cmd) + "\n")
    srv = subprocess.Popen(cmd, stdout=log, stderr=log)
    rows = []
    try:
        for _ in range(300):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2); break
            except Exception:
                if srv.poll() is not None:
                    print("engine exited", srv.returncode); return 2
                time.sleep(2)
        for k, p in enumerate(probs):
            q = ("Solve the following AIME problem. Reason step by step, then give the final answer, an integer from 0 to 999, "
                 "in \\boxed{}.\n\n" + p["problem"])
            body = {"messages": [{"role": "user", "content": q}], "temperature": 0, "seed": 42, "max_tokens": a.max_tokens,
                    "cache_prompt": False, "mtp_steps": 0 if a.no_mtp else 2, "enable_thinking": not a.no_think,
                    "reasoning_effort": a.effort}
            t0 = time.time()
            r = post("/v1/chat/completions", body)
            dt = time.time() - t0
            msg = r["choices"][0]["message"]
            text = (msg.get("reasoning_content") or "") + (msg.get("content") or "")
            got = parse_int(last_boxed(msg.get("content") or "") or last_boxed(text))
            row = {"i": k, "id": p["id"], "answer": int(p["answer"]), "got": got, "correct": got == int(p["answer"]),
                   "tokens": r["usage"]["completion_tokens"], "finish": r["choices"][0]["finish_reason"], "wall_s": round(dt, 1),
                   "tg_tok_s": r.get("x_stats", {}).get("tg_tok_s")}
            rows.append(row); print(json.dumps(row), flush=True)
    finally:
        srv.terminate()
        try: srv.wait(30)
        except Exception: srv.kill()
    n = len(rows); c = sum(r["correct"] for r in rows)
    summ = {"name": a.name, "passes": a.passes, "omega": a.omega, "ref": a.ref, "think": not a.no_think, "effort": a.effort, "mtp": not a.no_mtp, "max_tokens": a.max_tokens,
            "problems": n, "correct": c, "truncated": sum(r["finish"] == "length" for r in rows),
            "mean_tokens": sum(r["tokens"] for r in rows) / max(n, 1), "total_wall_s": round(sum(r["wall_s"] for r in rows), 1),
            "mean_wall_s": round(sum(r["wall_s"] for r in rows) / max(n, 1), 1),
            "tokens_per_correct": (sum(r["tokens"] for r in rows) / c) if c else None}
    json.dump({"summary": summ, "rows": rows}, open(os.path.join(out, f"quality_{a.name}.json"), "w"), indent=1)
    print(json.dumps(summ))
    return 0


if __name__ == "__main__":
    sys.exit(main())
