#!/usr/bin/env python3
"""Link checker for site/. Internal links, assets and #anchors are always checked.
`--external` also sends a HEAD request to every http(s) link (CI uses it). Exit 1 on any broken link."""
import re, sys, urllib.request, urllib.error
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urldefrag, urljoin, urlparse

ROOT = Path(__file__).resolve().parent
class P(HTMLParser):
    def __init__(s): super().__init__(); s.links = []; s.ids = set()
    def handle_starttag(s, tag, attrs):
        d = dict(attrs)
        if d.get("id"): s.ids.add(d["id"])
        for k in ("href", "src"):
            if d.get(k): s.links.append(d[k])
        if tag == "meta" and d.get("property") == "og:image": s.links.append(d["content"])

pages = {}
for f in sorted(ROOT.rglob("*.html")):
    p = P(); p.feed(f.read_text(encoding="utf-8")); pages[f] = p
bad, ext = [], set()
for f, p in pages.items():
    for link in p.links:
        if link.startswith(("mailto:", "data:", "javascript:")): continue
        if link.startswith(("http://", "https://")):
            if link.startswith("https://mcpe500.github.io/legacy1070qi38/"):
                link = link.replace("https://mcpe500.github.io/legacy1070qi38/", "", 1) or "./"
                target = (ROOT / link.split("#")[0]).resolve()
                if not target.exists(): bad.append((f.name, link, "og/self URL has no file"))
            else: ext.add(link)
            continue
        url, frag = urldefrag(link)
        target = (f.parent / url).resolve() if url else f
        if target.is_dir(): target = target / "index.html"
        if not target.exists(): bad.append((str(f.relative_to(ROOT)), link, "missing file")); continue
        if frag and target.suffix == ".html" and frag not in pages.get(target, P()).ids:
            bad.append((str(f.relative_to(ROOT)), link, "missing anchor"))
if "--external" in sys.argv:
    for u in sorted(ext):
        for attempt in range(3):
            try:
                req = urllib.request.Request(u, method="HEAD", headers={"User-Agent": "legacy1070qi38-linkcheck"})
                urllib.request.urlopen(req, timeout=20); break
            except urllib.error.HTTPError as e:
                if e.code in (403, 405, 429) and attempt < 2: continue
                bad.append(("external", u, "HTTP %d" % e.code)); break
            except Exception as e:
                if attempt == 2: bad.append(("external", u, str(e)))
print("pages: %d, external links: %d" % (len(pages), len(ext)))
for b in bad: print("BROKEN", *b)
sys.exit(1 if bad else 0)
