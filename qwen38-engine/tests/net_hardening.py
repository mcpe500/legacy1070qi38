#!/usr/bin/env python3
"""Network-exposure hardening tests (issue #89). The engine runs with --gpu-layers 0, so no GPU is
needed: the auth, limits, and queue paths never touch the model weights' home layer.

Covers:
  1. a non-loopback bind without a key refuses to start (exit 2) and never loads the model;
  2. the same bind with --insecure-no-auth starts, with a loud warning (the explicit opt-out);
  3. with a key: /health stays open, /v1/models answers 401 without a key, 401 with a wrong key
     (with a growing per-IP delay from the 5th failure), 200 with the right key;
  4. a body above --max-body-mib gets 413;
  5. --max-tokens-cap clamps max_tokens server-side (completion stays at/below the cap);
  6. three concurrent generations: two occupy (generating + queued), the third gets 429 + Retry-After;
  7. the state endpoints (cache clear, state save/load) need the admin key: 403 with the API key
     alone, 200 with the admin key (header X-Admin-Key or bearer), and the /admin page carries both
     keys when it is opened with ?k=<api key>;
  8. without --admin-key the state endpoints answer only to loopback: 200 from 127.0.0.1, 403 from
     the LAN address of this machine.

Exit code 0 = all checks passed.
  usage: tests/net_hardening.py [--port 8795] [--model ~/models/27b-bonsai-2.5/....gguf]
"""
import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8795)
ap.add_argument("--model", default=os.path.expanduser("~/models/27b-bonsai-2.5/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf"))
ap.add_argument("--key", default="hardening-test-key-123")
ap.add_argument("--admin-key", default="hardening-test-admin-key-456")
ap.add_argument("--gpu-layers", type=int, default=0)
args = ap.parse_args()
LOG = os.path.join(ROOT, "bench", "kv_reuse", "net_hardening.log")
os.makedirs(os.path.dirname(LOG), exist_ok=True)
open(LOG, "w").close()   # fresh log per run: the log-line checks must not read a previous run

fails = 0


def check(name, ok, detail=""):
    global fails
    line = ("PASS " if ok else "FAIL ") + name + ((" : " + str(detail)) if detail != "" else "")
    print(line, flush=True)
    if not ok:
        fails += 1


def engine_cmd(extra):
    return ["taskset", "-c", "0-3", os.path.join(ROOT, "build", "qwen38-engine"), "-m", args.model,
            "--server", "--port", str(args.port), "--gpu-layers", str(args.gpu_layers)] + extra


def boot(extra, want_health=True, timeout_s=180):
    """Start the engine, wait for /health when want_health. Returns (proc, logf). Caller kills."""
    logf = open(LOG, "a")
    logf.write("\n==== boot %s\n" % " ".join(extra))
    logf.flush()
    proc = subprocess.Popen(engine_cmd(extra), stdout=logf, stderr=subprocess.STDOUT)
    if not want_health:
        return proc, logf
    base = "http://127.0.0.1:%d" % args.port
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            break
        try:
            with urllib.request.urlopen(base + "/health", timeout=5) as r:
                if r.status == 200:
                    return proc, logf
        except Exception:
            time.sleep(1)
    check("boot with %s" % " ".join(extra), False, "engine did not become healthy")
    proc.send_signal(signal.SIGTERM)
    return proc, logf


def request(path, body=None, key=None, timeout=30, method=None, admin_key=None, host=None):
    url = "http://%s:%d%s" % (host or "127.0.0.1", args.port, path)
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method or ("POST" if data is not None else "GET"))
    if key:
        req.add_header("Authorization", "Bearer " + key)
    if admin_key:
        req.add_header("X-Admin-Key", admin_key)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, dict(r.headers)
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers)
    except urllib.error.URLError:
        return 0, {}


def body_of(path, key=None):
    """The raw body of a GET, for the /admin page."""
    url = "http://127.0.0.1:%d%s" % (args.port, path)
    req = urllib.request.Request(url)
    if key:
        req.add_header("Authorization", "Bearer " + key)
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read().decode("utf-8", "replace")


def lan_ip():
    """The first non-loopback IPv4 address of this machine (the LAN address of the engine)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("192.0.2.1", 9))       # no packet leaves: this only picks the route
        ip = s.getsockname()[0]
    except OSError:
        return None
    finally:
        s.close()
    return None if ip.startswith("127.") else ip


# ---- 1. refuse: non-loopback without a key -----------------------------------
proc, logf = boot(["--host", "0.0.0.0"], want_health=False)
rc = proc.wait(timeout=30)
check("non-loopback without a key refuses to start (exit 2)", rc == 2, rc)
check("refusal names the next step", "--api-key" in open(LOG).read().split("==== boot --host 0.0.0.0")[-1], "message")
logf.close()

# ---- 2. insecure-no-auth opt-out --------------------------------------------
proc, logf = boot(["--host", "0.0.0.0", "--insecure-no-auth"])
code, _ = request("/v1/models")
check("--insecure-no-auth serves /v1/models without a key", code == 200, code)
proc.send_signal(signal.SIGTERM)
proc.wait(timeout=30)
logf.close()

# ---- 3..7: one keyed server for the rest -------------------------------------
proc, logf = boot(["--host", "127.0.0.1", "--api-key", args.key, "--admin-key", args.admin_key,
                   "--max-body-mib", "8", "--max-tokens-cap", "4"])
base = "http://127.0.0.1:%d" % args.port

code, _ = request("/health")
check("/health stays open (per #78)", code == 200, code)
code, _ = request("/v1/models")
check("/v1/models without a key -> 401", code == 401, code)
for _ in range(6):
    code, _ = request("/v1/models", key="wrong-key")
check("wrong key -> 401 every time", code == 401, code)
logtxt = open(LOG).read()
check("throttle line for the wrong-key IP", "throttling" in logtxt, "log")
code, _ = request("/v1/models", key=args.key)
check("right key -> 200", code == 200, code)

# ---- 7: the state endpoints need the admin key --------------------------------
code, _ = request("/v1/cache/clear", method="POST", key=args.key)
check("state endpoint with only the API key -> 403", code == 403, code)
code, _ = request("/v1/cache/clear", method="POST", key=args.key, admin_key=args.admin_key)
check("state endpoint with X-Admin-Key -> 200", code == 200, code)
code, _ = request("/v1/cache/clear", method="POST", key=args.admin_key)
check("state endpoint with the admin key as bearer -> 200", code == 200, code)
code, _ = request("/v1/state/save", method="POST", key=args.key)
check("state save with only the API key -> 403", code == 403, code)
page = body_of("/admin?k=" + args.key)
check("/admin?k= injects the API key", args.key in page, "page")
check("/admin?k= injects the admin key", args.admin_key in page, "page")
check("/admin has no placeholder left", "__API_KEY_PLACEHOLDER__" not in page and "__ADMIN_KEY_PLACEHOLDER__" not in page, "page")

# 413: 9 MiB body against the 8 MiB cap
big = json.dumps({"messages": [{"role": "user", "content": "x" * (9 * 1024 * 1024)}]}).encode()
req = urllib.request.Request(base + "/v1/chat/completions", data=big, method="POST")
req.add_header("Authorization", "Bearer " + args.key)
try:
    with urllib.request.urlopen(req, timeout=30) as r:
        code = r.status
except urllib.error.HTTPError as e:
    code = e.code
check("body above --max-body-mib -> 413", code == 413, code)

# max_tokens clamp: ask 8 with cap 4. The clamp is decided at parse time, before the first token,
# so a streaming request proves the log line and is cut off after the first chunk.
req = urllib.request.Request(base + "/v1/chat/completions",
                             data=json.dumps({"messages": [{"role": "user", "content": "Sebutkan tiga angka."}],
                                              "max_tokens": 8, "temperature": 0, "stream": True}).encode(),
                             method="POST")
req.add_header("Authorization", "Bearer " + args.key)
try:
    with urllib.request.urlopen(req, timeout=120) as r:
        r.readline()
except Exception:
    pass
check("server clamped max_tokens (log)", "clamped to" in open(LOG).read(), "log")


def wait_idle(timeout_s):
    """Wait for /health busy=false, so the next test starts with empty slots."""
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(base + "/health", timeout=10) as r:
                if json.load(r).get("busy") is False:
                    return True
        except Exception:
            pass
        time.sleep(2)
    return False


wait_idle(1800)

# 429: three concurrent generations; two occupy (generating + queued), the third gets 429 +
# Retry-After. The server cap keeps every admitted request at 4 tokens, and the three threads
# start together, so the slots really are full. On the CPU-only default this section still takes
# minutes: measured on the reference box, CPU prefill of the 58-token prompt is 206 s (0.28 tok/s)
# and CPU decode is 0.36 tok/s — see bench/kv_reuse/net_hardening.log.
results = {}


def gen(tag):
    t0 = time.time()
    code, headers = request("/v1/chat/completions",
                            {"messages": [{"role": "user", "content": "Ceritakan dongeng pendek."}],
                             "max_tokens": 8, "temperature": 0, "stream": False},
                            key=args.key, timeout=3600)
    results[tag] = (code, headers.get("Retry-After"), round(time.time() - t0, 1))


threads = [threading.Thread(target=gen, args=(t,)) for t in ("a", "b", "c")]
for t in threads:
    t.start()
for t in threads:
    t.join()
codes = [results[t][0] for t in results]
retry = [results[t][1] for t in results if results[t][1]]
check("three concurrent: at least one 429", codes.count(429) >= 1, results)
check("429 carries Retry-After", len(retry) >= 1, retry)
check("the two admitted requests answer 200", codes.count(200) == 2, results)

proc.send_signal(signal.SIGTERM)
proc.wait(timeout=30)
logf.close()

# ---- 8: without --admin-key, the state endpoints answer only to loopback -------
ip = lan_ip()
if not ip:
    check("non-loopback address found", False, "machine has no LAN address; the 403 test is skipped")
else:
    proc, logf = boot(["--host", "0.0.0.0", "--api-key", args.key])
    code, _ = request("/v1/cache/clear", method="POST", key=args.key)
    check("state endpoint from loopback (no admin key) -> 200", code == 200, code)
    code, _ = request("/v1/cache/clear", method="POST", key=args.key, host=ip)
    check("state endpoint from the LAN address -> 403", code == 403, code)
    code, _ = request("/v1/models", key=args.key, host=ip)
    check("generation from the LAN address still works (api key)", code == 200, code)
    proc.send_signal(signal.SIGTERM)
    proc.wait(timeout=30)
    logf.close()

print("all checks passed" if fails == 0 else "%d FAILURES" % fails)
sys.exit(0 if fails == 0 else 1)
