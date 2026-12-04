#!/usr/bin/env python3
"""Scratch: a LONG cut reply (cached sequence longer than the next prompt) -> the checkpoint path must carry the reuse."""
import json, sys, time, urllib.request

BASE = "http://127.0.0.1:8768"


def post(path, body):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.loads(r.read().decode()), time.time() - t0


def turn(label, messages, max_tokens):
    body = {"model": "x", "messages": messages, "temperature": 0, "seed": 42, "max_tokens": max_tokens,
            "stream": False, "cache_prompt": True}
    js, wall = post("/v1/chat/completions", body)
    ch = js["choices"][0]
    x = js.get("x_stats", {})
    print(json.dumps({"turn": label, "finish": ch["finish_reason"], "prompt_tokens": js["usage"]["prompt_tokens"],
                      "completion": js["usage"]["completion_tokens"], "reused": x.get("reused_tokens"),
                      "reuse": x.get("reuse"), "prefill_s": round(x.get("prefill_s", 0), 2),
                      "wall_s": round(wall, 1), "tail": repr(ch["message"]["content"][-40:])}, ), flush=True)
    return ch["message"]["content"]


PAD = "Indonesia adalah negara kepulauan di Asia Tenggara. " * 90
q1 = PAD + "\nTulis uraian panjang tentang sejarah kota Bandung不少于 600 kata."
a1 = turn("T1-long", [{"role": "user", "content": q1}], 4096)
a2 = turn("T2", [{"role": "user", "content": q1},
                 {"role": "assistant", "content": a1},
                 {"role": "user", "content": "Ringkas dalam satu kalimat."}], 200)
a3 = turn("T3", [{"role": "user", "content": q1},
                 {"role": "assistant", "content": a1},
                 {"role": "user", "content": "Ringkas dalam satu kalimat."},
                 {"role": "assistant", "content": a2},
                 {"role": "user", "content": "Coba lagi dengan satu kalimat saja."}], 200)
print("DONE")
