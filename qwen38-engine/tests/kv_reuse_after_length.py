#!/usr/bin/env python3
"""Regression test for issue #100: after a reply that ends with finish_reason=length, the next turn must reuse the KV cache
instead of prefilling the whole conversation again.

What it checks (against a real engine, loopback):
  1. a reply cut by max_tokens is closed properly (the think block gets its closing tag), so the history of the next turn is
     the conversation the model really produced;
  2. the turn after that cut reuses at least 95% of its prompt (the criterion of issue #100) and prefills fast;
  3. a normal reply (finish_reason=stop) keeps reusing the cache;
  4. the engine reports the conversation checkpoint in /v1/stats.

The test drives the streaming API and echoes the raw streamed text back, exactly like the Rust client does
(client/crates/cli/src/tui/app.rs: finish_turn -> push_assistant_raw).

Exit code 0 = all checks passed.
  usage: tests/kv_reuse_after_length.py [--url http://127.0.0.1:8766] [--model ~/models/27b-bonsai-2.5/....gguf]
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--url", default="", help="use a running engine instead of starting one")
ap.add_argument("--port", type=int, default=8766)
ap.add_argument("--model", default=os.path.expanduser("~/models/27b-bonsai-2.5/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf"))
ap.add_argument("--ctx", type=int, default=8192)
ap.add_argument("--gpu-layers", type=int, default=64)
ap.add_argument("--reuse-min", type=float, default=95.0, help="minimum reuse percentage of the turn after a cut")
ap.add_argument("--fresh-max", type=int, default=128, help="maximum fresh (prefilled) tokens of the turn after a cut")
ap.add_argument("--pad", type=int, default=90, help="repetitions of the filler paragraph in the first question")
args = ap.parse_args()
LOG = os.path.join(ROOT, "bench", "kv_reuse", "kv_reuse_after_length.log")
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


def turn(base, messages, max_tokens):
    """One streaming turn. Returns the raw streamed text (the history the client echoes back) and the stats."""
    body = {"model": "qwen3.8-27b", "messages": messages, "temperature": 0, "seed": 42,
            "max_tokens": max_tokens, "stream": True, "cache_prompt": True}
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.time()
    text = ""
    x = {}
    finish = None
    with urllib.request.urlopen(req, timeout=3600) as r:
        buf = b""
        dec = __import__("codecs").getincrementaldecoder("utf-8")("replace")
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
    log = open(os.path.join(ROOT, "bench", "kv_reuse", "engine.log"), "w")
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
    # The first question carries a filler paragraph, so the conversation is big enough for the reuse percentage to mean
    # something (the same shape as the 30K session of issue #100).
    filler = "Indonesia adalah negara kepulauan di Asia Tenggara. " * args.pad
    q1 = filler + "\nTulis uraian panjang tentang sejarah kota Bandung, sedikitnya 600 kata."
    q2 = "Sekarang sebutkan 5 provinsi di Sumatera beserta ibukotanya."
    q3 = "Ringkas dalam satu kalimat."

    # Turn 1: a reply that is cut by max_tokens (the model keeps thinking, so max_tokens ends it).
    a1, t1 = turn(base, [{"role": "user", "content": q1}], 120)
    check("turn 1 ends with length", t1["finish"] == "length", t1["finish"])
    check("turn 1 reply is closed (think block closed)", a1.rstrip().endswith("</think>"), a1[-40:])

    # Turn 2: the same conversation plus one question. The cut reply must not cost a full prefill.
    a2, t2 = turn(base, [{"role": "user", "content": q1},
                         {"role": "assistant", "content": a1},
                         {"role": "user", "content": q2}], 120)
    pct = 100.0 * t2["reused_tokens"] / max(1, t2["prompt_tokens"])
    fresh = t2["prompt_tokens"] - t2["reused_tokens"]
    check("turn 2 reuses at least %.0f%% of the prompt" % args.reuse_min, pct >= args.reuse_min,
          "%.1f%% (%d of %d, reuse=%s)" % (pct, t2["reused_tokens"], t2["prompt_tokens"], t2["reuse"]))
    check("turn 2 prefills only the new question (at most %d fresh tokens)" % args.fresh_max, fresh <= args.fresh_max, fresh)
    check("turn 2 prefills fast (under 5 s)", (t2["prefill_s"] or 0) < 5.0, t2["prefill_s"])

    # Turn 3: a normal reply (the model finishes on its own) must keep reusing the cache.
    a3, t3 = turn(base, [{"role": "user", "content": q1},
                         {"role": "assistant", "content": a1},
                         {"role": "user", "content": q2},
                         {"role": "assistant", "content": a2},
                         {"role": "user", "content": q3}], 120)
    pct3 = 100.0 * t3["reused_tokens"] / max(1, t3["prompt_tokens"])
    fresh3 = t3["prompt_tokens"] - t3["reused_tokens"]
    check("turn 3 reuses at least %.0f%% of the prompt" % args.reuse_min, pct3 >= args.reuse_min,
          "%.1f%% (%d of %d, reuse=%s)" % (pct3, t3["reused_tokens"], t3["prompt_tokens"], t3["reuse"]))
    check("turn 3 prefills only the new question (at most %d fresh tokens)" % args.fresh_max, fresh3 <= args.fresh_max, fresh3)

    stats = get("/v1/stats", base)
    check("the engine reports a conversation checkpoint", stats.get("checkpoint_tokens", 0) > 0, stats.get("checkpoint_tokens"))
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
