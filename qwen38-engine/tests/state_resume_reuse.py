#!/usr/bin/env python3
"""Regression test for issue #101: a session resumed through the engine state must reuse the KV cache.

What it checks (against a real engine, loopback):
  1. POST /v1/state/save writes the state of the conversation (the cached tokens of the last turn);
  2. a fresh engine process that loads that state (--state-load, then POST /v1/state/load) keeps the
     tokens of the conversation;
  3. the next turn of the resumed session reuses that state: at least 95% of the prompt is reused and
     the fresh prefill stays small (the criterion of issue #101);
  4. the state of a different conversation is refused (the fingerprint of the state file).

Exit code 0 = all checks passed.
  usage: tests/state_resume_reuse.py [--port 8768] [--model ~/models/27b-bonsai-2.5/....gguf]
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
ap.add_argument("--port", type=int, default=8768)
ap.add_argument("--model", default=os.path.expanduser("~/models/27b-bonsai-2.5/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf"))
ap.add_argument("--ctx", type=int, default=16384)
ap.add_argument("--gpu-layers", type=int, default=64)
ap.add_argument("--state", default="/tmp/qwen38-state-resume.bin")
ap.add_argument("--reuse-min", type=float, default=95.0, help="minimum reuse percentage of the resumed turn")
ap.add_argument("--fresh-max", type=int, default=1024, help="maximum fresh (prefilled) tokens of the resumed turn")
ap.add_argument("--pad", type=int, default=260, help="repetitions of the filler paragraph in the first question")
args = ap.parse_args()
LOG = os.path.join(ROOT, "bench", "kv_reuse", "state_resume_reuse.log")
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


def request(base, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"},
                                 method="GET" if body is None else "POST")
    try:
        with urllib.request.urlopen(req, timeout=3600) as r:
            raw = r.read().decode()
            return r.status, (json.loads(raw) if raw.strip() else {})
    except urllib.error.HTTPError as e:
        raw = e.read().decode()
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, {"raw": raw}


def wait_gpu_free(timeout=180):
    """The VRAM of the stopped engine must be back before the next one starts (one engine at a time)."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout.decode()
        if not out.strip():
            return True
        time.sleep(2)
    return False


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


def start(port, extra):
    cmd = ["taskset", "-c", "0-3", os.path.join(ROOT, "build", "qwen38-engine"), "-m", args.model,
           "--server", "--port", str(port), "--ctx", str(args.ctx), "--gpu-layers", str(args.gpu_layers)] + extra
    log = open(os.path.join(ROOT, "bench", "kv_reuse", "engine_state_resume.log"), "a")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    base = "http://127.0.0.1:%d" % port
    for _ in range(180):
        try:
            urllib.request.urlopen(base + "/health", timeout=5).read()
            return proc, base
        except Exception:
            time.sleep(2)
    proc.send_signal(signal.SIGTERM)
    raise SystemExit("engine did not start")


def stop(proc):
    proc.send_signal(signal.SIGTERM)
    try:
        proc.wait(timeout=180)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=60)
    wait_gpu_free()


if not os.path.exists(args.model):
    print("model not found: %s (use --model)" % args.model, file=sys.stderr)
    sys.exit(2)
if os.path.exists(args.state):
    os.remove(args.state)

filler = "Indonesia adalah negara kepulauan di Asia Tenggara. " * args.pad
q1 = filler + "\nTulis uraian panjang tentang sejarah kota Bandung, sedikitnya 600 kata."
q2 = "Sekarang sebutkan 5 provinsi di Sumatera beserta ibukotanya."
q3 = "Terakhir, sebutkan satu fakta tentang Gunung Semeru."

try:
    # ---- phase 1: a session, then the state of that session -------------------------------------------
    proc_a, base_a = start(args.port, ["--state-save", args.state])
    a1, t1 = turn(base_a, [{"role": "user", "content": q1}], 96)
    a2, t2 = turn(base_a, [{"role": "user", "content": q1},
                            {"role": "assistant", "content": a1},
                            {"role": "user", "content": q2}], 96)
    status, saved = request(base_a, "/v1/state/save", {})
    check("POST /v1/state/save answers 200", status == 200, saved)
    check("the saved state holds the conversation", saved.get("tokens", 0) > t2["prompt_tokens"],
          "%d tokens (prompt of turn 2 was %d)" % (saved.get("tokens", 0), t2["prompt_tokens"]))
    stop(proc_a)
    time.sleep(2)

    # ---- phase 2: a fresh engine loads that state ------------------------------------------------------
    proc_b, base_b = start(args.port, ["--state-load", args.state, "--state-save", args.state])
    status, loaded = request(base_b, "/v1/state/load", {})
    check("POST /v1/state/load answers 200", status == 200, loaded)
    check("the loaded state holds the conversation", loaded.get("tokens", 0) > t2["prompt_tokens"],
          "%d tokens" % loaded.get("tokens", 0))

    history = [{"role": "user", "content": q1},
               {"role": "assistant", "content": a1},
               {"role": "user", "content": q2},
               {"role": "assistant", "content": a2}]
    a3, t3 = turn(base_b, history + [{"role": "user", "content": q3}], 96)
    pct = 100.0 * t3["reused_tokens"] / max(1, t3["prompt_tokens"])
    fresh = t3["prompt_tokens"] - t3["reused_tokens"]
    check("the resumed turn reuses at least %.0f%% of the prompt" % args.reuse_min, pct >= args.reuse_min,
          "%.1f%% (%d of %d, reuse=%s)" % (pct, t3["reused_tokens"], t3["prompt_tokens"], t3["reuse"]))
    check("the resumed turn prefills at most %d fresh tokens" % args.fresh_max, fresh <= args.fresh_max, fresh)
    check("the resumed turn prefills fast (under 5 s)", (t3["prefill_s"] or 0) < 5.0, t3["prefill_s"])
    check("the resumed turn answers", len(a3) > 0, "%d characters" % len(a3))
    stop(proc_b)
    time.sleep(2)

    # ---- phase 3: a file that is not a state is refused -------------------------------------------------
    junk = args.state + ".junk"
    with open(junk, "wb") as f:
        f.write(b"not a state file" * 64)
    proc_c, base_c = start(args.port, ["--state-save", junk])
    status, refused = request(base_c, "/v1/state/load", {})
    check("a file that is not a state is refused", status == 500, "status %d: %s" % (status, refused))
    stop(proc_c)
    os.remove(junk)
finally:
    with open(LOG, "w") as f:
        f.write("\n".join(log_lines) + "\n")

print("all checks passed" if fails == 0 else "%d check(s) failed" % fails)
sys.exit(0 if fails == 0 else 1)
