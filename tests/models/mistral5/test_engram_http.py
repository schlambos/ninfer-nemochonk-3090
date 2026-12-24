#!/usr/bin/env python3
"""Regression checks for the Engram split-UTF-8 HTTP failure.

Run against any loopback server with the exact validation prompt and the multilingual/emoji set.
Exit status is non-zero if a request is not HTTP 200, returns no text, or returns invalid UTF-8.
"""
import argparse, json, urllib.request, urllib.error

PROMPTS = [
    "Rocket 🚀 and 🧑🏽‍💻; 🐈‍⬛!",
    "Quelle est la capitale du Pérou ?  café e\u0301",
    "北京、東京、日本語。什么是光合作用？",
    "Tab\t\t  left  \r\n  next\n\nend   ",
    "العربية हिन्दी Ελληνικά １２３！",
    "A 🦦   三 🦜 z /test/foo.py:32\n\t",
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    results = []
    for i, prompt in enumerate(PROMPTS):
        body = json.dumps({"prompt": prompt, "max_tokens": 8, "temperature": 0.0, "stream": False}).encode()
        req = urllib.request.Request(args.url.rstrip("/") + "/v1/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                raw = r.read(); status = r.status
        except urllib.error.HTTPError as e:
            raw = e.read(); status = e.code
        item = {"index": i, "prompt": prompt, "status": status}
        if status == 200:
            try:
                j = json.loads(raw.decode("utf-8"))
                text = j["choices"][0]["text"]
                item["text"] = text
                okay = isinstance(text, str) and len(text) > 0
            except Exception as exc:  # malformed response is a failure
                item["error"] = str(exc); okay = False
        else:
            item["error"] = raw.decode("utf-8", "replace")[:300]; okay = False
        results.append((item, okay))
    if args.json:
        with open(args.json, "w") as f:
            json.dump([x for x, _ in results], f, ensure_ascii=False, indent=1)
    bad = [(i, x) for i, (x, okay) in enumerate(results) if not okay]
    print(json.dumps({"requests": len(results), "failed": bad}, ensure_ascii=False))
    return 1 if bad else 0

if __name__ == "__main__":
    raise SystemExit(main())
