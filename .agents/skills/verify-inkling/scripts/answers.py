"""Score public answers on the real local endpoint. Save only the final answers."""
import argparse
import json
import urllib.request

CASES = [
    ("arithmetic", "A train covers 180 km in 2.5 hours, then 120 km in 1.5 hours. What was its average speed for the entire trip? Return only the integer in km/h.", "75"),
    ("ordering", "A finished before B. C finished after B. D finished before A. Who finished second? Answer with just a letter.", "A"),
    ("python", "What does this Python code print? Return just the integer. x=[1,2]; y=x; x=x+[3]; y.append(4); print(sum(x)*sum(y))", "42"),
    ("instruction", "Return exactly the value from the newest record, preserving case. At 09:02 the value was wREN. At 09:07 it was KestRel. At 09:03 it was swift.", "KestRel"),
    ("reading", "Mira packed seven red and five blue balls. She removed two red balls, added one blue ball, then returned one red ball. How many balls are in the bag? Answer with just an integer.", "12"),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="http://127.0.0.1:18080")
    ap.add_argument("--effort", default="none", choices=["none", "medium", "high"])
    ap.add_argument("--max-tokens", type=int, default=1024, choices=range(1, 8193), metavar="1..8192")
    args = ap.parse_args()
    results = []
    for name, prompt, expected in CASES:
        payload = dict(model="inkling-mini", temperature=0, max_tokens=args.max_tokens,
                       reasoning_effort=args.effort, messages=[dict(role="user", content=prompt)])
        req = urllib.request.Request(args.url + "/v1/chat/completions",
                                     data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=240) as response:
            result = json.load(response)
        choice = result["choices"][0]
        answer = choice["message"]["content"].strip()
        results.append(dict(case=name, expected=expected, answer=answer, passed=answer == expected and choice["finish_reason"] == "stop",
                            finish_reason=choice["finish_reason"]))
    print(json.dumps(results, indent=2))
    return 0 if all(row["passed"] for row in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
