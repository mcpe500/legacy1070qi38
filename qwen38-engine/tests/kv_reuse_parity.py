#!/usr/bin/env python3
"""Parity test for issue #100: reusing the KV cache must not change the answer.

The engine is asked the same question twice with the same history:
  1. with the cache (cache_prompt=true): the prompt tokens of the history are reused;
  2. without the cache (cache_prompt=false): the whole prompt is prefilled again.
Both runs build the same prompt (the same tokens, because the history carries the exact tokens of the
previous reply), so the answers must be identical, token for token. A different answer would mean the
reused KV state is not the state of the same tokens.

The test drives the streaming API and echoes the raw streamed text back, exactly like the Rust client does
(client/crates/cli/src/tui/app.rs: finish_turn -> push_assistant_raw).

Exit code 0 = all checks passed.
  usage: tests/kv_reuse_parity.py [--url http://127.0.0.1:8766] [--model ~/models/27b-bonsai-2.5/....gguf]
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--url", default="", help="use a running engine instead of starting one")
ap.add_argument("--port", type=int, default=8766)
ap.add_argument("--model", default=os.path.expanduser("~/models/27b-bonsai-2.5/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf"))
ap.add_argument("--ctx", type=int, default=8192)
ap.add_argument("--gpu-layers", type=int, default=64)
ap.add_argument("--max-tokens", type=int, default=96)
ap.add_argument("--pad", type=int, default=90, help="repetitions of the filler paragraph in the first question")
args = ap.parse_args()
LOG = os.path.join(ROOT, "bench", "kv_reuse", "kv_reuse_parity.log")
os.makedirs(os.path.dirname(LOG), exist_ok=True)

fails = 0
log_lines = []


def check(name, ok, detail=""):
    global fails
    line = ("PASS " if ok else "FAIL ") + name + ((" : " + str(detail)) if detail != "" else "")
    print(line, flush=True)
    log_lines.append(line)
    if not ok:
        fails += 1


def get(path, base):
    with urllib.request.urlopen(base + path, timeout=30) as r:
        return json.loads(r.read().decode())


def turn(base, messages, max_tokens, cache_prompt):
    """One streaming turn. Returns the raw streamed text and the stats of the run."""
    body = {"model": "qwen3.8-27b", "messages": messages, "temperature": 0, "seed": 42,
            "max_tokens": max_tokens, "stream": True, "cache_prompt": cache_prompt}
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.time()
    text = ""
    x = {}
    finish = None
    with urllib.request.urlopen(req, timeout=3600) as r:
        buf = b""
        while True:
            chunk = r.read(4096)
            if not chunk:
                break
            buf += chunk
            while b"\n\n" in buf:
                part, buf = buf.split(b"\n\n", 1)
                if not part.startswith(b"data: "):
                    continue
                payload = part[6:].decode("utf-8", "replace")
                if payload.strip() == "[DONE]":
                    continue
                js = json.loads(payload)
                for ch in js.get("choices", []):
                    d = ch.get("delta", {})
                    if d.get("content"):
                        text += d["content"]
                    if ch.get("finish_reason"):
                        finish = ch["finish_reason"]
                if "x_stats" in js:
                    x = js["x_stats"]
    info = {"finish": finish, "prompt_tokens": x.get("prompt_tokens", 0),
            "completion_tokens": x.get("completion_tokens", 0), "reused_tokens": x.get("reused_tokens", 0),
            "reuse": x.get("reuse"), "prefill_s": x.get("prefill_s"), "wall_s": round(time.time() - t0, 1)}
    log_lines.append("turn: " + json.dumps(info))
    return text, info


proc = None
base = args.url.rstrip("/")
if not base:
    base = "http://127.0.0.1:%d" % args.port
    if not os.path.exists(args.model):
        print("model not found: %s (use --model)" % args.model, file=sys.stderr)
        sys.exit(2)
    cmd = ["taskset", "-c", "0-3", os.path.join(ROOT, "build", "qwen38-engine"), "-m", args.model,
           "--server", "--port", str(args.port), "--ctx", str(args.ctx), "--gpu-layers", str(args.gpu_layers)]
    log = open(os.path.join(ROOT, "bench", "kv_reuse", "engine_parity.log"), "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    for _ in range(180):
        try:
            get("/health", base)
            break
        except Exception:
            time.sleep(2)
    else:
        print("engine did not start", file=sys.stderr)
        proc.send_signal(signal.SIGTERM)
        sys.exit(2)

try:
    filler = "Indonesia adalah negara kepulauan di Asia Tenggara. " * args.pad
    q1 = filler + "\nTulis uraian panjang tentang sejarah kota Bandung, sedikitnya 600 kata."
    q2 = "Sekarang sebutkan 5 provinsi di Sumatera beserta ibukotanya."

    a1, t1 = turn(base, [{"role": "user", "content": q1}], args.max_tokens, True)
    check("turn 1 answers", len(a1) > 0, "%d characters" % len(a1))

    history = [{"role": "user", "content": q1}, {"role": "assistant", "content": a1},
               {"role": "user", "content": q2}]

    a_reuse, t_reuse = turn(base, history, args.max_tokens, True)
    a_fresh, t_fresh = turn(base, history, args.max_tokens, False)

    check("both runs build the same prompt", t_reuse["prompt_tokens"] == t_fresh["prompt_tokens"],
          "%d vs %d tokens" % (t_reuse["prompt_tokens"], t_fresh["prompt_tokens"]))
    pct = 100.0 * t_reuse["reused_tokens"] / max(1, t_reuse["prompt_tokens"])
    check("the cached run reuses the history", t_reuse["reused_tokens"] > 0,
          "%.1f%% (%d of %d, reuse=%s)" % (pct, t_reuse["reused_tokens"], t_reuse["prompt_tokens"], t_reuse["reuse"]))
    check("the uncached run prefills everything", t_fresh["reused_tokens"] == 0, t_fresh["reused_tokens"])

    same = a_reuse == a_fresh
    detail = ""
    if not same:
        n = min(len(a_reuse), len(a_fresh))
        k = next((j for j in range(n) if a_reuse[j] != a_fresh[j]), n)
        detail = "first difference at %d: cached=%r fresh=%r" % (k, a_reuse[k:k + 40], a_fresh[k:k + 40])
    check("the answer is identical with and without the cache", same, detail)
finally:
    with open(LOG, "w") as f:
        f.write("\n".join(log_lines) + "\n")
    if proc is not None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=120)
        except subprocess.TimeoutExpired:
            proc.kill()

print("all checks passed" if fails == 0 else "%d check(s) failed" % fails)
sys.exit(0 if fails == 0 else 1)
