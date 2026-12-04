#!/usr/bin/env python3
"""Mock HTTP/SSE end-to-end test for webapp, /admin, and --api-key auth routes without needing a GPU or GGUF model."""
import hmac
import http.client
import http.server
import json
import os
import sys
import threading
import urllib.parse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INDEX_HTML = open(os.path.join(ROOT, "webui", "index.html"), encoding="utf-8").read()
ADMIN_HTML = open(os.path.join(ROOT, "webui", "admin.html"), encoding="utf-8").read()
TEMML_JS = open(os.path.join(ROOT, "webui", "temml.min.js"), encoding="utf-8").read()
API_KEY = "test-secret-key-1234"


def check_auth(headers, expected):
    if not expected:
        return True
    auth = headers.get("Authorization", "")
    if not auth.startswith("Bearer "):
        return False
    return hmac.compare_digest(auth[7:], expected)


class MockHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    expected_key = API_KEY

    def log_message(self, fmt, *args):
        pass

    def _send(self, code, ctype, body):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        qs = urllib.parse.parse_qs(parsed.query)
        if parsed.path == "/":
            return self._send(200, "text/html; charset=utf-8", INDEX_HTML)
        if parsed.path == "/assets/temml.js":
            return self._send(200, "application/javascript; charset=utf-8", TEMML_JS)
        if parsed.path == "/health":
            return self._send(200, "application/json", json.dumps({"status": "ok", "busy": False}))
        if parsed.path == "/v1/models":
            return self._send(200, "application/json", json.dumps({"object": "list", "data": [{"id": "qwen3.8-27b"}]}))
        if parsed.path == "/v1/stats":
            if not check_auth(self.headers, self.expected_key):
                return self._send(401, "application/json", json.dumps({"error": {"message": "invalid or missing API key", "type": "unauthorized"}}))
            return self._send(200, "application/json", json.dumps({
                "vram_mib": 7100.0, "rss_mib": 9200.0, "busy": False, "cached_tokens": 128,
                "ctx": 4096, "gpu_layers": 40, "kv": "iso3", "mtp_available": True, "tg_tok_s": 27.21,
                "model_name": "Ternary-Bonsai-2.5-27B", "model_file": "bonsai-2.5-27b.gguf",
                "api_key_set": bool(self.expected_key), "lan_ips": ["192.168.1.42"], "requests": 1,
            }))
        if parsed.path == "/admin":
            q_ok = bool(self.expected_key) and "k" in qs and hmac.compare_digest(qs["k"][0], self.expected_key)
            injected = self.expected_key if (check_auth(self.headers, self.expected_key) or q_ok) else ""
            html = ADMIN_HTML.replace("__API_KEY_PLACEHOLDER__", injected, 1)
            return self._send(200, "text/html; charset=utf-8", html)
        return self._send(404, "application/json", json.dumps({"error": {"message": "not found", "type": "not_found"}}))

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        _ = self.rfile.read(length) if length > 0 else b""
        if not check_auth(self.headers, self.expected_key):
            return self._send(401, "application/json", json.dumps({"error": {"message": "invalid or missing API key", "type": "unauthorized"}}))
        if self.path == "/v1/cache/clear":
            return self._send(200, "application/json", '{"status":"ok"}')
        if self.path in ("/v1/state/save", "/v1/state/load"):
            return self._send(200, "application/json", json.dumps({"status": "ok", "tokens": 128, "bytes": 1048576, "seconds": 0.1, "path": "/tmp/state.bin"}))
        if self.path == "/v1/chat/completions":
            chunks = [
                'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n',
                'data: {"choices":[{"delta":{"content":"<think>ok</think>Hello"}}]}\n\n',
                'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"completion_tokens":3}}\n\n',
                'data: [DONE]\n\n',
            ]
            return self._send(200, "text/event-stream", "".join(chunks))
        return self._send(404, "application/json", "{}")


def req(port, method, path, headers=None, body=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    c.request(method, path, body=body, headers=headers or {})
    r = c.getresponse()
    data = r.read().decode("utf-8")
    c.close()
    return r.status, r.getheader("Content-Type"), data


def main():
    fails = 0
    def check(name, ok, detail=""):
        nonlocal fails
        print(("PASS " if ok else "FAIL ") + name + ((" : " + str(detail)) if (detail and not ok) else ""))
        if not ok:
            fails += 1

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        st, _, b = req(port, "GET", "/")
        check("GET / serves index.html", st == 200 and b == INDEX_HTML)
        st_t, ct_t, b_t = req(port, "GET", "/assets/temml.js")
        check("GET /assets/temml.js serves temml", st_t == 200 and "application/javascript" in ct_t and b_t == TEMML_JS)
        check("GET /health open without key", req(port, "GET", "/health")[0] == 200)
        check("GET /v1/models open without key", req(port, "GET", "/v1/models")[0] == 200)
        check("GET /v1/stats without key -> 401", req(port, "GET", "/v1/stats")[0] == 401)
        check("GET /v1/stats wrong key -> 401", req(port, "GET", "/v1/stats", {"Authorization": "Bearer wrong"})[0] == 401)
        st, _, sb = req(port, "GET", "/v1/stats", {"Authorization": "Bearer " + API_KEY})
        check("GET /v1/stats valid key -> 200 + lan_ips + tg_tok_s", st == 200 and "192.168.1.42" in sb and "27.21" in sb)
        check("POST /v1/cache/clear without key -> 401", req(port, "POST", "/v1/cache/clear")[0] == 401)
        check("POST /v1/cache/clear valid key -> 200", req(port, "POST", "/v1/cache/clear", {"Authorization": "Bearer " + API_KEY})[0] == 200)
        check("POST /v1/state/save without key -> 401", req(port, "POST", "/v1/state/save")[0] == 401)
        check("POST /v1/state/save valid key -> 200", req(port, "POST", "/v1/state/save", {"Authorization": "Bearer " + API_KEY})[0] == 200)
        check("POST /v1/state/load without key -> 401", req(port, "POST", "/v1/state/load")[0] == 401)
        check("POST /v1/state/load valid key -> 200", req(port, "POST", "/v1/state/load", {"Authorization": "Bearer " + API_KEY})[0] == 200)
        st, _, ab0 = req(port, "GET", "/admin")
        check("GET /admin without key -> 200, key not leaked", st == 200 and API_KEY not in ab0)
        st, _, ab1 = req(port, "GET", "/admin", {"Authorization": "Bearer " + API_KEY})
        check("GET /admin with Bearer key injects key", st == 200 and API_KEY in ab1)
        st, _, ab2 = req(port, "GET", "/admin?k=" + API_KEY)
        check("GET /admin?k=<key> injects key", st == 200 and API_KEY in ab2)
        st, _, sse = req(port, "POST", "/v1/chat/completions", {"Authorization": "Bearer " + API_KEY, "Content-Type": "application/json"}, '{"messages":[{"role":"user","content":"hi"}]}')
        check("POST /v1/chat/completions valid key -> SSE [DONE]", st == 200 and "data: [DONE]" in sse)
        check("OPTIONS /v1/chat/completions -> 204", req(port, "OPTIONS", "/v1/chat/completions")[0] == 204)
    finally:
        srv.shutdown()
        srv.server_close()

    print("\nresult: %s (%d failed)" % ("PASS" if fails == 0 else "FAIL", fails))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
