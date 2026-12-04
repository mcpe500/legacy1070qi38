#!/usr/bin/env python3
"""Headless tests of the WebUI logic. Runs the real JavaScript of webui/index.html in QuickJS (pip install quickjs):
the <script id="core"> block (ThinkParser, SSEParser, buildRequest, ReplyState) is evaluated and fuzzed; the <script id="ui">
block is only compiled (syntax check), since it needs a DOM. Exit code 0 = all passed."""
import itertools
import json
import os
import re
import sys

import quickjs

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
html = open(os.path.join(ROOT, "webui", "index.html"), encoding="utf-8").read()
md_js = re.search(r'<script id="md">(.*?)</script>', html, re.S).group(1)
core = re.search(r'<script id="core">(.*?)</script>', html, re.S).group(1)
ui = re.search(r'<script id="ui">(.*?)</script>', html, re.S).group(1)
fails = 0


def check(name, ok, detail=""):
    global fails
    print(("PASS " if ok else "FAIL ") + name + ((" : " + detail) if (detail and not ok) else ""))
    if not ok:
        fails += 1


ctx = quickjs.Context()
ctx.eval(core)
ctx.eval("""
function runParser(chunks) {            // returns {think, answer, raw, thinking, thinkDone, switches}
  var r = new ReplyState(), sw = 0;
  for (var i = 0; i < chunks.length; i++) { var ev = r.push(chunks[i], false); for (var j = 0; j < ev.length; j++) if (ev[j].type === 'switch') sw++; }
  r.push('', true);
  return JSON.stringify({think: r.think, answer: r.answer, raw: r.raw, thinking: r.thinking, thinkDone: r.thinkDone, sw: sw});
}
function runSSE(chunks) { var p = new SSEParser(), out = []; for (var i = 0; i < chunks.length; i++) out = out.concat(p.push(chunks[i])); return JSON.stringify(out); }
function req(s, m) { return JSON.stringify(buildRequest(s, m)); }
""")


def parse(chunks):
    return json.loads(ctx.eval("runParser(%s)" % json.dumps(chunks)))


# ---- ThinkParser: every way of cutting the stream into 1, 2 or 3 chunks gives the same result as one chunk
samples = [
    "<think>\nI need to add 2 and 2.\n</think>\n\nThe answer is 4.",
    "<think>\n\n</think>\n\nOK",
    "<think>\nuse a < b and <thin and </thi in text\n</think>\n\nx <b>bold</b> <think",
    "plain answer without tags",
    "<think>\nunfinished reasoning that never closes <",
    "<think>\nA\n</think>\n\nB <think>\nC\n</think>\n\nD",
    "<think>é日本語🙂\n</think>\n\nünïcode",
]
for s in samples:
    ref = parse([s])
    bad = None
    for i in range(len(s) + 1):
        r = parse([s[:i], s[i:]])
        if (r["think"], r["answer"]) != (ref["think"], ref["answer"]):
            bad = ("2-split", i, r); break
    if not bad:
        for i, j in itertools.combinations(range(len(s) + 1), 2):
            r = parse([s[:i], s[i:j], s[j:]])
            if (r["think"], r["answer"]) != (ref["think"], ref["answer"]):
                bad = ("3-split", i, j, r); break
    if not bad:
        r = parse(list(s))  # one character per chunk
        if (r["think"], r["answer"]) != (ref["think"], ref["answer"]):
            bad = ("1-char", r)
    check("ThinkParser split-invariant: %r" % s[:40], bad is None, str(bad))
    check("ThinkParser keeps raw text: %r" % s[:40], parse(list(s))["raw"] == s)

r = parse(["<think>\nreasoning", " here\n</", "think>\n\nFinal", " answer"])
check("think/answer content", r["think"] == "\nreasoning here\n" and r["answer"] == "Final answer", str(r))
check("answer loses the blank lines after </think>", parse(["<think>x</think>\n\n  hi"])["answer"] == "hi")
check("two switches per block", parse(["<think>a</think>b"])["sw"] == 2)
check("unfinished block stays in thinking mode", parse(["<think>abc"])["thinking"] is True)
check("a lone '<' at the end is flushed at the end of the stream", parse(["hello <"])["answer"] == "hello <")
check("held-back tag prefix is not lost", parse(["a <thi", "nk>b</think>c"])["think"] == "b")

# ---- SSEParser
stream = 'data: {"a":1}\n\ndata: {"b":2}\n\ndata: [DONE]\n\n'
exp = ['{"a":1}', '{"b":2}', "[DONE]"]
ok = True
for i in range(len(stream) + 1):
    if json.loads(ctx.eval("runSSE(%s)" % json.dumps([stream[:i], stream[i:]]))) != exp:
        ok = False; break
check("SSEParser: events cut at every position", ok)
check("SSEParser: CRLF", json.loads(ctx.eval("runSSE(%s)" % json.dumps(['data: x\r\n\r\ndata: y\r\n\r\n']))) == ["x", "y"])
check("SSEParser: comment lines and partial event are ignored", json.loads(ctx.eval("runSSE(%s)" % json.dumps([': keepalive\n\ndata: z']))) == [])

# ---- buildRequest
s = dict(temperature="0.8", top_k="40", top_p="0.9", min_p="0.05", repeat_penalty="1.1", presence_penalty="0.3", seed="", max_tokens="128",
         mtp_steps="2", reasoning_effort="low", enable_thinking=True, cache_prompt=True)
b = json.loads(ctx.eval("req(%s, %s)" % (json.dumps(s), json.dumps([{"role": "user", "content": "hi"}]))))
check("buildRequest numbers", b["temperature"] == 0.8 and b["top_k"] == 40 and b["top_p"] == 0.9 and b["min_p"] == 0.05 and b["repeat_penalty"] == 1.1
      and b["presence_penalty"] == 0.3 and b["max_tokens"] == 128 and b["mtp_steps"] == 2 and b["stream"] is True)
check("buildRequest: empty seed is omitted", "seed" not in b)
s2 = dict(s, seed="7", mtp_steps="9", max_tokens="0", enable_thinking=False)
b = json.loads(ctx.eval("req(%s, [])" % json.dumps(s2)))
check("buildRequest: seed, clamps", b["seed"] == 7 and b["mtp_steps"] == 3 and b["max_tokens"] == 1 and b["enable_thinking"] is False)

# ---- stop strings, adaptive MTP and PLD in the request
ctx.eval("function stops(t) { return JSON.stringify(parseStops(t)); }")
check("parseStops: one per line, empty lines dropped", json.loads(ctx.eval("stops(%s)" % json.dumps("###\n\nEND\n"))) == ["###", "END"])
check("parseStops: \\n and \\t escapes", json.loads(ctx.eval("stops(%s)" % json.dumps("a\\nb\nc\\td"))) == ["a\nb", "c\td"])
check("parseStops: at most 4", len(json.loads(ctx.eval("stops(%s)" % json.dumps("1\n2\n3\n4\n5\n6")))) == 4)
check("parseStops: non-string -> []", json.loads(ctx.eval("stops(undefined)")) == [])
b0 = json.loads(ctx.eval("req(%s, [])" % json.dumps(s)))
check("buildRequest: adaptive MTP on and PLD off by default, no stop field", b0["mtp_adaptive"] is True and b0["pld"] is False and "stop" not in b0)
b1 = json.loads(ctx.eval("req(%s, [])" % json.dumps(dict(s, mtp_adaptive=False, pld=True, stop="###\n\\n\\nUser:"))))
check("buildRequest: toggles and stop array", b1["mtp_adaptive"] is False and b1["pld"] is True and b1["stop"] == ["###", "\n\nUser:"])

# ---- the UI script compiles (syntax) and only touches elements that exist in the page
try:
    quickjs.Context().eval("(function(){" + ui + "\n})")
    check("UI script compiles", True)
except Exception as e:
    check("UI script compiles", False, str(e))
ids = set(re.findall(r'\$\(\'([A-Za-z_]+)\'\)', ui))
html_ids = set(re.findall(r'id="([A-Za-z_]+)"', html))
missing = sorted(i for i in ids if i not in html_ids)
check("every $('id') used by the UI exists in the page", not missing, str(missing))
for k in ["temperature", "top_k", "top_p", "min_p", "repeat_penalty", "presence_penalty", "seed", "max_tokens", "mtp_steps",
          "t_pp", "t_tg", "t_ttft", "t_acc", "t_vram", "t_rss", "t_pld", "t_fill", "pld", "mtp_adaptive", "stop"]:
    check("control / telemetry element #%s exists" % k, k in html_ids)
no_ext = not re.search(r'(src|href)\s*=\s*["\']https?://', html) and "cdn" not in html.lower() and "@import" not in html
check("no external dependency (no CDN, no remote src/href)", no_ext)
check("page size under 100 KB", len(html.encode()) < 100 * 1024, str(len(html.encode())))

# ---- MD + Temml rendering in QuickJS
temml_path = os.path.join(ROOT, "webui", "temml.min.js")
check("webui/temml.min.js exists", os.path.isfile(temml_path))
md_ctx = quickjs.Context()
md_ctx.eval("var window = globalThis, document = { createElement: function(){ return {}; } };")
md_ctx.eval(open(temml_path, encoding="utf-8").read())
md_ctx.eval(md_js)
md_h = md_ctx.eval('MD.render("## Title\\n\\n| A | B |\\n|---|---|\\n| 1 | 2 |\\n\\n```py\\nprint(1)\\n```\\n\\n$x^2$ and $$y=1$$")')
check("MD.render: heading, table, codeblock + Copy, MathML", "<h3>Title</h3>" in md_h and "<table>" in md_h and 'data-copy="code">Copy</button>' in md_h and "<math" in md_h)
md_open = md_ctx.eval('MD.render("```js\\nconst a = 1;")')
check("MD.render: unterminated streaming fence stays codeblock", 'class="codeblock"' in md_open and "const a = 1;" in md_open)
md_xss = md_ctx.eval('MD.render("<script>alert(1)</script> [x](javascript:alert(1))")')
check("MD.render: escapes HTML and blocks javascript: links", "<script>" not in md_xss and "<a " not in md_xss)

# ---- UI init + DOM stubs in QuickJS: setup link /?k= (bug 1), Connect persistence (bug 2), copyText fallback (bug 5)
dom_stub = """
function mkEl(id) {
  var el = { id: id || '', style: {}, className: '', textContent: '', innerHTML: '', value: '', checked: false,
    type: id === 'enable_thinking' || id === 'cache_prompt' || id === 'autocollapse' || id === 'mtp_adaptive' || id === 'pld' ? 'checkbox' : 'text',
    children: [], dataset: {}, listeners: {},
    classList: { add: function(){}, remove: function(){}, toggle: function(){}, contains: function(){ return false; } },
    addEventListener: function(ev, fn) { (this.listeners[ev] = this.listeners[ev] || []).push(fn); },
    appendChild: function(c) { this.children.push(c); if (c.id) els[c.id] = c; return c; },
    insertBefore: function(c) { this.children.unshift(c); return c; },
    removeChild: function(c) { this.children = this.children.filter(function(x){ return x !== c; }); }, remove: function() {}, setAttribute: function() {}, select: function() {},
    closest: function() { return null; }, querySelector: function() { return null; }
  };
  return el;
}
var els = {}, store = {}, copied = [], replacedUrl = null, fetched = [];
var window = globalThis;
window.isSecureContext = false;
window.history = { replaceState: function(_a, _b, u) { replacedUrl = u; } };
var history = window.history;
var navigator = {};
var location = { search: '?k=secret123', pathname: '/', port: '8080', hostname: '192.0.2.10', protocol: 'http:', hash: '' };
var localStorage = { getItem: function(k){ return store.hasOwnProperty(k) ? store[k] : null; }, setItem: function(k, v){ store[k] = String(v); } };
function URLSearchParams(s) {
  var m = /[?&]k=([^&]+)/.exec(s || '');
  this.get = function(k) { return (k === 'k' && m) ? decodeURIComponent(m[1]) : null; };
  this.delete = function() {}; this.toString = function() { return ''; };
}
var document = {
  getElementById: function(id) { return els[id] || (els[id] = mkEl(id)); },
  createElement: function(tag) { return mkEl(''); },
  addEventListener: function() {},
  body: mkEl('body'),
  execCommand: function(cmd) { if (cmd === 'copy') { copied.push(document.body.children[0].value); return true; } return false; }
};
function setInterval() { return 1; }
function setTimeout() { return 1; }
function fetch(url, opts) {
  fetched.push({ url: url, auth: opts && opts.headers && opts.headers.Authorization });
  return { then: function() { return this; }, catch: function() { return this; } };
}
"""
ui_ctx = quickjs.Context()
ui_ctx.eval(dom_stub)
ui_ctx.eval(md_js + "\n" + core + "\n(function(){" + ui + "\n})();")
check("UI init: /?k= sets localStorage['qwen38.api_key']", ui_ctx.eval("store['qwen38.api_key']") == "secret123")
check("UI init: /?k= strips query via window.history.replaceState", ui_ctx.eval("replacedUrl") == "/")
check("UI init: first /v1/stats fetch sends Bearer secret123", ui_ctx.eval("fetched[0] && fetched[0].auth") == "Bearer secret123")

# Header model name from /v1/stats
ui_ctx3 = quickjs.Context()
ui_ctx3.eval(dom_stub)
ui_ctx3.eval("""
fetch = function() {
  var body = { vram_mib: 7100, rss_mib: 9200, busy: false, model_name: 'Ternary-Bonsai-2.5-27B', tg_tok_s: 27.2 };
  return { then: function(fn) { var v = fn({ status: 200, json: function(){ return body; } }); return { then: function(fn2){ fn2(v); return { catch: function(){} }; }, catch: function(){} }; }, catch: function(){} };
};
""")
ui_ctx3.eval(md_js + "\n" + core + "\n(function(){" + ui + "\n})();")
check("UI stats: updates #sub_model from /v1/stats model_name",
      ui_ctx3.eval("els['sub_model'] && els['sub_model'].textContent") == "Ternary-Bonsai-2.5-27B · GTX 1070 Ti")

# Connect button persistence (bug 2): start without ?k=, trigger 401 -> showAuthNotice -> click Connect -> verify localStorage
ui_ctx2 = quickjs.Context()
ui_ctx2.eval(dom_stub.replace("'?k=secret123'", "''"))
ui_ctx2.eval("""
fetch = function(url, opts) {
  fetched.push({ url: url, auth: opts && opts.headers && opts.headers.Authorization });
  return {
    then: function(fn) {
      if (fetched.length === 1) { var r = fn({ status: 401, json: function(){ return {}; } }); return { then: function(){ return this; }, catch: function(){ return this; } }; }
      return { then: function(){ return this; }, catch: function(){ return this; } };
    },
    catch: function() { return this; }
  };
};
""")
ui_ctx2.eval(md_js + "\n" + core + "\n(function(){" + ui + "\n})();")
ui_ctx2.eval("""
var notice = els['chat'].children[0];
notice.children[1].value = 'pasted-key-99';
notice.children[2].listeners['click'][0]();
""")
check("UI Connect: persists key to localStorage['qwen38.api_key']", ui_ctx2.eval("store['qwen38.api_key']") == "pasted-key-99")
check("UI Connect: subsequent /v1/stats sends Bearer pasted-key-99", ui_ctx2.eval("fetched[1] && fetched[1].auth") == "Bearer pasted-key-99")

# ---- admin dashboard (webui/admin.html)
admin_path = os.path.join(ROOT, "webui", "admin.html")
admin_html = open(admin_path, encoding="utf-8").read()
admin_js = re.search(r'<script>(.*?)</script>', admin_html, re.S).group(1)
try:
    quickjs.Context().eval("(function(){" + admin_js + "\n})")
    check("admin.html script compiles", True)
except Exception as e:
    check("admin.html script compiles", False, str(e))

admin_ids = set(re.findall(r'\$\("([A-Za-z0-9_]+)"\)', admin_js))
admin_html_ids = set(re.findall(r'id="([A-Za-z0-9_]+)"', admin_html))
admin_missing = sorted(i for i in admin_ids if i not in admin_html_ids)
check("admin.html: every $('id') exists in the page", not admin_missing, str(admin_missing))
check("admin.html: __API_KEY_PLACEHOLDER__ appears once", admin_html.count("__API_KEY_PLACEHOLDER__") == 1)
admin_no_ext = not re.search(r'(src|href)\s*=\s*["\']https?://', admin_html) and "cdn" not in admin_html.lower() and "@import" not in admin_html
check("admin.html: no external dependency", admin_no_ext)
check("admin.html: page size under 100 KB", len(admin_html.encode()) < 100 * 1024, str(len(admin_html.encode())))

qr_code = admin_js[admin_js.index("// qrcode-generator"):admin_js.index("\n  // Connection card setup")]
try:
    qr_ctx = quickjs.Context()
    qr_ctx.eval(qr_code)
    svg_out = qr_ctx.eval('qrSVG("http://192.0.2.10:8080/?k=0123456789abcdef0123456789abcdef")')
    check("admin.html: qrSVG generates valid SVG", svg_out.startswith("<svg") and "<rect" in svg_out and svg_out.endswith("</svg>"))
    # Verify QR finder patterns & separators are intact (all 3 corners have 7x7 finder + 1-module white separator)
    m_vb = re.search(r'viewBox="0 0 (\d+) (\d+)"', svg_out)
    sz = int(m_vb.group(1)) // 4
    dark = set((int(x) // 4, int(y) // 4) for x, y in re.findall(r'<rect x="(\d+)" y="(\d+)"', svg_out))
    def has_finder(cx, cy):
        return (cx, cy) in dark and (cx + 6, cy + 6) in dark and (cx + 3, cy + 3) in dark and (cx + 1, cy + 1) not in dark
    seps_ok = all((7 + 4, 4 + i) not in dark and (4 + i, 7 + 4) not in dark for i in range(8)) and \
              all((sz - 12, 4 + i) not in dark and (sz - 11 + i, 11) not in dark for i in range(7)) and \
              all((4 + i, sz - 12) not in dark and (11, sz - 11 + i) not in dark for i in range(7))
    check("admin.html: qrSVG finder patterns + separators valid",
          has_finder(4, 4) and has_finder(sz - 11, 4) and has_finder(4, sz - 11) and seps_ok)
except Exception as e:
    check("admin.html: qrSVG generates valid SVG", False, str(e))

# Admin copy fallback in non-secure context (bug 5)
adm_ctx = quickjs.Context()
adm_ctx.eval(dom_stub.replace("'?k=secret123'", "'?k=admkey123'"))
adm_ctx.eval("(function(){" + admin_js.replace("__API_KEY_PLACEHOLDER__", "") + "\n})();")
adm_ctx.eval("els['btn_copy_url'].listeners['click'][0](); els['btn_copy_setup'].listeners['click'][0]();")
check("admin.html: Copy URL & setup link work without navigator.clipboard (LAN fallback)",
      adm_ctx.eval("copied[0] === 'http://192.0.2.10:8080' && copied[1] === 'http://192.0.2.10:8080/?k=admkey123'"))
qr_html = adm_ctx.eval("els['qr_svg'].innerHTML")
check("admin.html: initial applyKeyUI() renders real QR SVG (not QR unavailable)",
      qr_html.startswith("<svg") and "<rect" in qr_html and "QR unavailable" not in qr_html)

# Issue #89: behind the TLS proxy the page is https:// on the default port (location.port == ""),
# so the setup URL must keep https:// and must not grow a trailing colon. The admin key rides in
# the header for the state buttons.
tls_ctx = quickjs.Context()
tls_ctx.eval(dom_stub.replace("port: '8080'", "port: ''")
                     .replace("protocol: 'http:'", "protocol: 'https:'")
                     .replace("'?k=secret123'", "'?k=admkey123'"))
tls_ctx.eval("(function(){" + admin_js.replace("__API_KEY_PLACEHOLDER__", "")
              .replace("__ADMIN_KEY_PLACEHOLDER__", "admkey123") + "\n})();")
check("admin.html: https proxy URL keeps https and drops the empty port",
      tls_ctx.eval("els['a_lan_url'].textContent") == "https://192.0.2.10",
      tls_ctx.eval("els['a_lan_url'].textContent"))
tls_ctx.eval("els['btn_copy_setup'].listeners['click'][0]();")
check("admin.html: setup link carries the key over https",
      tls_ctx.eval("copied[0]") == "https://192.0.2.10/?k=admkey123",
      tls_ctx.eval("copied[0]"))

print("\nresult: %s (%d failed)" % ("PASS" if fails == 0 else "FAIL", fails))
sys.exit(1 if fails else 0)
