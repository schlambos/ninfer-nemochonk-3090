#!/usr/bin/env python3
"""Regression checks for the Engram split-UTF-8 HTTP failure.

Run against loopback servers with the exact failing validation prompt and the multilingual/emoji
set, graft on and off. Every request must return HTTP 200 and a valid JSON completion; the
rocket/ZWJ prompt must return text. A short language-fragment prompt that the model ends with EOS
is accepted only with a normal stop finish and a recorded completion token; a longer instruction
variant must return text.
"""
import argparse, json, urllib.request, urllib.error

PROMPTS = [
    "Rocket 🚀 and 🧑🏽‍💻; 🐈‍⬛!",
    "Quelle est la capitale du Pérou ?  café e\u0301",
    "北京、東京、日本語。什么是光合作用？",
    "Tab\t\t  left  \r\n  next\n\nend   ",
    "العربية हिन्दी Ελληνικά １２３！",
    "A 🦦   三 🦜 z /test/foo.py:32\n\t",
    "Translate this multilingual sentence into English: العربية हिन्दी Ελληνικά １２３！",
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    results = []
    for i, prompt in enumerate(PROMPTS):
        body = json.dumps({"prompt": prompt, "max_tokens": 16 if i == 6 else 8,
                           "temperature": 0.0, "stream": False}).encode()
        req = urllib.request.Request(args.url.rstrip("/") + "/v1/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                raw = r.read(); status = r.status
        except urllib.error.HTTPError as e:
            raw = e.read(); status = e.code
        item = {"index": i, "prompt": prompt, "status": status}
        okay = status == 200
        if status == 200:
            try:
                encoded = raw.decode("utf-8")           # invalid UTF-8 or malformed JSON fails
                j = json.loads(encoded)
                choice = j["choices"][0]
                text = choice["text"]
                usage = j.get("usage", {})
                item.update({"text": text, "finish_reason": choice.get("finish_reason"), "usage": usage})
                if not isinstance(text, str):
                    okay = False
                elif i == 0 or i == 6:
                    okay = okay and len(text) > 0
                elif i == 4 and len(text) == 0:
                    # The model emits EOS immediately for this fragment on every arm; accept only
                    # a normal stop with one completion token, never a transport failure.
                    okay = okay and choice.get("finish_reason") == "stop" and \
                        usage.get("completion_tokens", 0) >= 1
                else:
                    okay = okay and len(text) > 0
            except Exception as exc:
                item["error"] = str(exc); okay = False
        else:
            item["error"] = raw.decode("utf-8", "replace")[:300]; okay = False
        results.append((item, okay))
    if args.json:
        with open(args.json, "w") as f:
            json.dump([x for x, _ in results], f, ensure_ascii=False, indent=1)
    bad = [(i, x) for i, (x, okay) in enumerate(results) if not okay]
    print(json.dumps({"requests": len(results), "http_200": sum(x["status"] == 200 for x, _ in results),
                      "nonempty": sum(bool(x.get("text")) for x, _ in results), "failed": bad},
                     ensure_ascii=False))
    return 1 if bad else 0

if __name__ == "__main__":
    raise SystemExit(main())
