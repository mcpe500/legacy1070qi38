#!/usr/bin/env python3
"""Scratch (stream path, like the Rust client): a long reply, then two more turns. The history is the raw streamed text."""
import json, sys, time, urllib.request

BASE = "http://127.0.0.1:8768"


def turn_stream(label, messages, max_tokens):
    body = {"model": "x", "messages": messages, "temperature": 0, "seed": 42, "max_tokens": max_tokens,
            "stream": True, "cache_prompt": True}
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.time()
    text, x, finish = "", {}, None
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
    print(json.dumps({"turn": label, "finish": finish, "prompt_tokens": x.get("prompt_tokens"),
                      "completion": x.get("completion_tokens"), "reused": x.get("reused_tokens"),
                      "reuse": x.get("reuse"), "prefill_s": round(x.get("prefill_s", 0), 2),
                      "wall_s": round(time.time() - t0, 1), "tail": repr(text[-40:])}, ), flush=True)
    return text


PAD = "Indonesia adalah negara kep Wilcox".replace("Wilcox", " kepulauan di Asia Tenggara. ") * 90
q1 = PAD + "\nTulis uraian panjang tentang sejarah kota Bandung不少于 600 kata."
a1 = turn_stream("T1-long", [{"role": "user", "content": q1}], 4096)
a2 = turn_stream("T2", [{"role": "user", "content": q1},
                         {"role": "assistant", "content": a1},
                         {"role": "user", "content": "Ringkas dalam satu kalimat."}], 200)
a3 = turn_stream("T3", [{"role": "user", "content": q1},
                         {"role": "assistant", "content": a1},
                         {"role": "user", "content": "Ringkas dalam satu kalimat."},
                         {"role": "assistant", "content": a2},
                         {"role": "user", "content": "Coba lagi dengan satu kalimat saja."}], 200)
print("DONE")
