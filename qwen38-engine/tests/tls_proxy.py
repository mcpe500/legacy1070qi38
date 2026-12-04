#!/usr/bin/env python3
"""TLS proof for issue #89: the bearer key must not be readable in the packets on the path.

A raw packet capture needs CAP_NET_RAW, and a plain user has none. So the whole stack runs inside
a network namespace (`unshare -r -n`), where this process is root and may capture:

  1. the engine listens on 127.0.0.1 only (the proxy is the only thing that faces the network),
  2. Caddy terminates TLS on 8443 and forwards to the engine,
  3. tcpdump records the loopback traffic while the client sends the API key over https,
  4. the same key is then sent over plain http to the engine, and that capture MUST show the key.

Step 4 is the control: it proves the capture really sees the request bytes, so the absence of the
key in the TLS capture means the link is encrypted, not that the capture was empty.

When the machine allows it, the client also connects from a second network namespace over a veth
pair (10.0.0.2 → 10.0.0.1): a different network stack, the closest thing to another machine that
runs without a second box.

Usage: tests/tls_proxy.py [--model PATH] [--caddy PATH] [--port 8899] [--proxy-port 8443]
Exit code 0 = the proof passed.
"""
import argparse
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGDIR = os.path.join(ROOT, "bench", "kv_reuse", "tls_proxy")

ap = argparse.ArgumentParser()
ap.add_argument("--model", default=os.path.expanduser("~/models/27b-bonsai-2.5/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf"))
ap.add_argument("--caddy", default=os.environ.get("CADDY_BIN", ""))
ap.add_argument("--port", type=int, default=8899)
ap.add_argument("--proxy-port", type=int, default=8443)
ap.add_argument("--inner", action="store_true", help="internal: run inside the namespace")
args = ap.parse_args()

API_KEY = "tls-proof-key-0123456789abcdef"
fails = 0


def check(name, ok, detail=""):
    global fails
    print(("PASS " if ok else "FAIL ") + name + ((" : " + str(detail)) if detail != "" else ""), flush=True)
    if not ok:
        fails += 1


def http_code(url, key=None, timeout=30, cacert=None):
    """GET with an optional bearer key. Returns the status code (0 on a transport error)."""
    import ssl
    ctx = None
    if cacert:
        ctx = ssl.create_default_context(cafile=cacert)
    req = urllib.request.Request(url)
    if key:
        req.add_header("Authorization", "Bearer " + key)
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code
    except Exception:
        return 0


def find_caddy(explicit):
    for cand in [explicit, os.environ.get("CADDY_BIN", ""), shutil.which("caddy") or "",
                 os.path.expanduser("~/.local/bin/caddy")]:
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def run_inner():
    """Everything below runs inside the network namespace (this process is root there)."""
    os.makedirs(LOGDIR, exist_ok=True)
    work = os.path.join(LOGDIR, "inner")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work, exist_ok=True)
    caddy = find_caddy(args.caddy)
    if not caddy:
        print("FAIL caddy not found: put the binary in ~/.local/bin/caddy or pass --caddy PATH", flush=True)
        return 1
    if not os.path.isfile(args.model):
        print("FAIL model not found: %s" % args.model, flush=True)
        return 1

    subprocess.run(["ip", "link", "set", "lo", "up"], check=True)

    engine_log = open(os.path.join(work, "engine.log"), "w")
    engine = subprocess.Popen(
        ["taskset", "-c", "0-3", os.path.join(ROOT, "build", "qwen38-engine"), "-m", args.model,
         "--server", "--host", "127.0.0.1", "--port", str(args.port), "--gpu-layers", "0",
         "--api-key", API_KEY, "--admin-key", "tls-proof-admin-key"],
        stdout=engine_log, stderr=subprocess.STDOUT)
    caddy_proc = None
    tcpdump = None
    try:
        base = "http://127.0.0.1:%d" % args.port
        ready = False
        t0 = time.time()
        while time.time() - t0 < 300:
            if engine.poll() is not None:
                break
            if http_code(base + "/health") == 200:
                ready = True
                break
            time.sleep(1)
        if not ready:
            print("FAIL engine not ready inside the namespace", flush=True)
            return 1
        check("engine alive on 127.0.0.1 (closed to the network)", True)

        # --- Caddy with its own CA, in front of the engine --------------------------
        data_dir = os.path.join(work, "xdg")
        caddy_env = dict(os.environ)
        caddy_env["XDG_DATA_HOME"] = data_dir
        caddy_env["XDG_CONFIG_HOME"] = os.path.join(work, "xdg-config")
        caddyfile = os.path.join(work, "Caddyfile")
        with open(caddyfile, "w") as f:
            f.write("{\n\tadmin off\n\tpersist_config off\n\tauto_https disable_redirects\n}\n\n")
            f.write("https://127.0.0.1:%d {\n\ttls internal\n\treverse_proxy 127.0.0.1:%d\n}\n"
                    % (args.proxy_port, args.port))
        caddy_log = open(os.path.join(work, "caddy.log"), "w")
        caddy_proc = subprocess.Popen(
            [caddy, "run", "--config", caddyfile, "--adapter", "caddyfile"],
            stdout=caddy_log, stderr=subprocess.STDOUT, env=caddy_env)
        ca_crt = os.path.join(data_dir, "caddy", "pki", "authorities", "local", "root.crt")
        https_base = "https://127.0.0.1:%d" % args.proxy_port
        ready = False
        t0 = time.time()
        while time.time() - t0 < 120:
            if caddy_proc.poll() is not None:
                break
            if os.path.isfile(ca_crt) and http_code(https_base + "/health", cacert=ca_crt) == 200:
                ready = True
                break
            time.sleep(1)
        if not ready:
            print("FAIL TLS proxy not ready", flush=True)
            print(open(os.path.join(work, "caddy.log")).read()[-2000:], flush=True)
            return 1
        check("TLS proxy ready (Caddy + local CA)", True)

        # --- the capture: https leg -------------------------------------------------
        # Only the port of the proxy: the leg from Caddy to the engine stays on plain http inside
        # this machine (that is the point of the loopback bind) and would show the key.
        tls_raw = os.path.join(work, "https.frames")
        tcpdump = subprocess.Popen([sys.executable, os.path.join(ROOT, "tests", "sniff.py"),
                                    "lo", tls_raw, "10", str(args.proxy_port)])
        time.sleep(2)
        code = http_code(https_base + "/v1/models", key=API_KEY, cacert=ca_crt)
        check("https + right key -> 200", code == 200, code)
        code = http_code(https_base + "/v1/models", cacert=ca_crt)
        check("https without a key -> 401", code == 401, code)
        tcpdump.wait(timeout=60)
        tcpdump = None
        data = open(tls_raw, "rb").read()
        check("TLS capture contains packets", len(data) > 100, "%d byte" % len(data))
        check("key absent from the TLS capture", API_KEY.encode() not in data, "cari key polos")
        check("TLS capture contains the handshake (0x16 0x03)", b"\x16\x03" in data, "handshake")

        # --- the control: plain http leg, same key ---------------------------------
        http_raw = os.path.join(work, "http.frames")
        tcpdump = subprocess.Popen([sys.executable, os.path.join(ROOT, "tests", "sniff.py"),
                                    "lo", http_raw, "10", str(args.port)])
        time.sleep(2)
        code = http_code(base + "/v1/models", key=API_KEY)
        check("plain http + right key -> 200 (control)", code == 200, code)
        tcpdump.wait(timeout=60)
        tcpdump = None
        data = open(http_raw, "rb").read()
        check("control: the key IS visible in the plain-http capture", API_KEY.encode() in data,
              "the capture must contain the plaintext key")

        # --- another network stack: veth + second namespace -------------------------
        other = os.path.join(work, "other.pcap")
        child = None
        try:
            subprocess.run(["ip", "link", "add", "veth0", "type", "veth", "peer", "name", "veth1"], check=True)
            subprocess.run(["ip", "addr", "add", "10.0.0.1/24", "dev", "veth0"], check=True)
            subprocess.run(["ip", "link", "set", "veth0", "up"], check=True)
            child = subprocess.Popen(["unshare", "-r", "-n", "--map-root-user", "sleep", "300"])
            time.sleep(1)
            subprocess.run(["ip", "link", "set", "veth1", "netns", str(child.pid)], check=True)
            ns = ["nsenter", "-t", str(child.pid), "-n"]
            subprocess.run(ns + ["ip", "addr", "add", "10.0.0.2/24", "dev", "veth1"], check=True)
            subprocess.run(ns + ["ip", "link", "set", "veth1", "up"], check=True)
            subprocess.run(ns + ["ip", "link", "set", "lo", "up"], check=True)
            # the proxy must listen on the veth address too
            with open(caddyfile, "w") as f:
                f.write("{\n\tadmin off\n\tpersist_config off\n\tauto_https disable_redirects\n}\n\n")
                f.write("https://10.0.0.1:%d {\n\ttls internal\n\treverse_proxy 127.0.0.1:%d\n}\n"
                        % (args.proxy_port, args.port))
            caddy_proc.send_signal(signal.SIGTERM)
            caddy_proc.wait(timeout=30)
            caddy_log = open(os.path.join(work, "caddy2.log"), "w")
            caddy_proc = subprocess.Popen(
                [caddy, "run", "--config", caddyfile, "--adapter", "caddyfile"],
                stdout=caddy_log, stderr=subprocess.STDOUT, env=caddy_env)
            t0 = time.time()
            ready = False
            while time.time() - t0 < 60:
                if http_code("https://10.0.0.1:%d/health" % args.proxy_port, cacert=ca_crt) == 200:
                    ready = True
                    break
                time.sleep(1)
            check("TLS proxy listening on 10.0.0.1 (veth address)", ready)
            tcpdump = subprocess.Popen([sys.executable, os.path.join(ROOT, "tests", "sniff.py"),
                                        "veth0", other, "10", str(args.proxy_port)])
            time.sleep(2)
            out = subprocess.run(ns + ["curl", "-s", "-o", "/dev/null", "-w", "%{http_code}",
                                        "--cacert", ca_crt, "-H", "Authorization: Bearer " + API_KEY,
                                        "https://10.0.0.1:%d/v1/models" % args.proxy_port],
                                capture_output=True, text=True, timeout=60)
            check("client in another namespace + right key -> 200", out.stdout.strip() == "200", out.stdout.strip())
            tcpdump.wait(timeout=60)
            tcpdump = None
            data = open(other, "rb").read()
            check("key absent from the veth capture (second namespace)", API_KEY.encode() not in data,
                  "%d byte" % len(data))
        except Exception as e:
            check("uji namespace kedua (veth)", False, str(e))
        finally:
            if child is not None:
                child.send_signal(signal.SIGTERM)
                child.wait(timeout=30)
        return 0 if fails == 0 else 1
    finally:
        if tcpdump is not None:
            tcpdump.kill()
            tcpdump.wait(timeout=30)
        if caddy_proc is not None:
            caddy_proc.send_signal(signal.SIGTERM)
            try:
                caddy_proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                caddy_proc.kill()
        engine.send_signal(signal.SIGTERM)
        try:
            engine.wait(timeout=60)
        except subprocess.TimeoutExpired:
            engine.kill()
        engine_log.close()


def main():
    if not args.inner:
        # The namespace needs unprivileged user namespaces; without them the capture is impossible.
        if shutil.which("unshare") is None:
            print("FAIL unshare tidak ada di sistem ini")
            return 1
        if os.geteuid() != 0 and not os.path.exists("/proc/sys/kernel/unprivileged_userns_clone"):
            print("FAIL kernel ini tidak punya user namespace tanpa root")
            return 1
        cmd = ["unshare", "-r", "-n", "--map-root-user", sys.executable, os.path.abspath(__file__), "--inner"]
        cmd += ["--model", args.model, "--port", str(args.port), "--proxy-port", str(args.proxy_port)]
        if args.caddy:
            cmd += ["--caddy", args.caddy]
        print("running the stack inside a network namespace (unshare -r -n) ...", flush=True)
        proc = subprocess.run(cmd)
        return proc.returncode
    run_inner()
    print("all checks passed" if fails == 0 else "%d FAILURES" % fails)
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
