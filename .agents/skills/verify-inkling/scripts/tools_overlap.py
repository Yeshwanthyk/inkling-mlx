"""Verify overlapping tool-server chats share a single generation slot, including SSE."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
import urllib.request


def get(url, data=None):
    req = urllib.request.Request(url, data=json.dumps(data).encode() if data else None,
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=30)


def answer(url, question, stream):
    data = dict(model="inkling-mini", temperature=0, max_tokens=128, reasoning_effort="medium", stream=stream,
                messages=[dict(role="user", content=question + " Reply with just the integer.")])
    with get(url + "/v1/chat/completions", data) as res:
        if not stream:
            return json.load(res)["choices"][0]["message"]["content"].strip()
        parts = []
        for line in res:
            if line.startswith(b"data: "):
                payload = line[6:].strip()
                if payload == b"[DONE]":
                    return "".join(parts).strip()
                choices = json.loads(payload)["choices"]
                if choices:
                    parts.append(choices[0]["delta"].get("content") or "")
        raise ValueError("stream ended before DONE")


def health(url):
    with get(url + "/health") as res:
        return json.load(res)["queue"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="http://127.0.0.1:18080")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        ap.error("choose a fresh output filename")
    initial = health(args.url)
    if initial["active"] or initial["waiting"]:
        ap.error("the coding endpoint is in use; run this check when idle")
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(answer, args.url, "What is 12 times 7?", True)
        while not first.done() and not health(args.url)["active"]:
            time.sleep(0.02)
        second = pool.submit(answer, args.url, "What is 17 plus 4?", False)
        overlap = False
        while not second.done():
            state = health(args.url)
            overlap |= (state["active"] == 1 and state["waiting"] == 1)
            time.sleep(0.04)
        answers = [first.result(), second.result()]
    final = health(args.url)
    passed = overlap and answers == ["84", "21"] and final["active"] == final["waiting"] == 0
    report = dict(passed=passed, observed_one_active_one_waiting=overlap, streaming_reply=answers[0],
                  second_reply=answers[1], before=initial, after=final)
    with args.out.open("x") as f:
        print(json.dumps(report, indent=2), file=f)
    print(json.dumps(report))
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
