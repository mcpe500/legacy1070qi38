#!/usr/bin/env python3
"""#100 repro: does KV reuse collapse on the turn AFTER a turn that ended finish_reason=length?

Sequence per case (non-stream, easy x_stats):
  clear cache -> T1 (long answer, max_tokens=LEN) -> T2 -> T3, record reused_tokens each turn.
Case A: every turn max_tokens=400 (long answers -> length endings).
Case B: control, max_tokens=60 (short answers -> natural stop).
"""
import json, sys, time, urllib.request

BASE = "http://127.0.0.1:8090"
PAD = ("Indonesia adalah negara kepulauan di Asia Tenggara. " * 90)  # ~2.7K tokens of filler


def post(path, body):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1200) as r:
        return json.loads(r.read().decode()), time.time() - t0


def turn(label, messages, max_tokens):
    body = {"model": "x", "messages": messages, "temperature": 0, "max_tokens": max_tokens,
            "stream": False, "cache_prompt": True}
    js, wall = post("/v1/chat/completions", body)
    ch = js["choices"][0]
    x = js.get("x_stats", {})
    print(json.dumps({
        "case": CASE, "turn": label, "finish": ch["finish_reason"],
        "prompt_tokens": js["usage"]["prompt_tokens"], "completion_tokens": js["usage"]["completion_tokens"],
        "reused_tokens": x.get("reused_tokens"), "reuse": x.get("reuse"),
        "prefill_s": round(x.get("prefill_s", 0), 1), "ttft_s": round(x.get("ttft_s", 0), 1),
        "tg_tok_s": round(x.get("tg_tok_s", 0), 1), "wall_s": round(wall, 1),
        "reply_head": ch["message"]["content"][:60].replace("\n", " "),
    }), flush=True)
    return ch["message"]["content"]


CASE = sys.argv[1] if len(sys.argv) > 1 else "A"
LEN = 400 if CASE == "A" else 60

post("/v1/cache/clear", {})
a1 = turn("T1", [{"role": "user", "content": PAD + "\nSebutkan 10 kota di Indonesia beserta ibukotannya, satu per baris."}], LEN)
a2 = turn("T2", [{"role": "user", "content": PAD + "\nSebutkan 10 kota di Indonesia beserta ibukotannya, satu per baris."},
                 {"role": "assistant", "content": a1},
                 {"role": "user", "content": "Sebutkan 10 kota lain beserta ibukotannya, satu per baris."}], LEN)
a3 = turn("T3", [{"role": "user", "content": PAD + "\nSebutkan 10 kota di Indonesia beserta ibukotannya, satu per baris."},
                 {"role": "assistant", "content": a1},
                 {"role": "user", "content": "Sebutkan 10 kota lain beserta ibukotannya, satu per baris."},
                 {"role": "assistant", "content": a2},
                 {"role": "user", "content": "Ringkas semua jawaban di atas dalam satu kalimat pendek."}], LEN)
print("CASE", CASE, "DONE", flush=True)