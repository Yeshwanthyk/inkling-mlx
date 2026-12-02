"""Drive a running 00-engine endpoint through retries, branch edits and multi-turn reuse."""
import argparse
import json
import re
import time

from e2e_serve import http_sse


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="http://127.0.0.1:18080")
    ap.add_argument("--model-id", default="inkling-mini")
    args = ap.parse_args()
    notes = " ".join(f"Entry {i}: a routine inspection found the equipment in good condition." for i in range(80))

    def document(code, question):
        return [{"role": "user", "content": f"The access word for the west vault is {code}. {notes} {question}"}]

    def run(label, messages, expected, min_hit=0, expect_miss=False, match_reply=None):
        payload = dict(messages=messages, model=args.model_id, stream=True, temperature=0,
                       max_tokens=128, stream_options=dict(include_usage=True))
        marks = []
        start = time.perf_counter()
        reply, usage = http_sse(args.url + "/v1/chat/completions", payload, timeout=240,
                                on_content=lambda: marks.append(time.perf_counter()))
        hits = usage["prompt_tokens_details"]["cached_tokens"]
        correct = re.sub(r"[^A-Z]", "", reply.upper()) == expected
        ok = correct and (hits == 0 if expect_miss else hits >= min_hit)
        if match_reply is not None:
            ok = ok and reply == match_reply
        print(json.dumps(dict(case=label, correct=correct, passed=ok, cached=hits,
                              prompt=usage["prompt_tokens"], reply=reply,
                              ttft_s=round(marks[0]-start, 3) if marks else None)), flush=True)
        assert ok, (label, reply, expected, hits, min_hit)
        return usage["prompt_tokens"], reply

    question = "Give only the access word for the west vault."
    a = document("MAPLE", question)
    n, first = run("cold", a, "MAPLE", expect_miss=True)
    run("identical retry", a, "MAPLE", min_hit=n-1, match_reply=first)
    run("new turn", a + [{"role": "assistant", "content": first},
                         {"role": "user", "content": "Repeat just that word."}], "MAPLE", min_hit=n-1)
    run("edited final question", document("MAPLE", "What is the west vault access word? Reply with that word alone."),
        "MAPLE", min_hit=n//2)
    run("edited opening fact", document("BIRCH", question), "BIRCH", expect_miss=True)
    run("return to earlier document", a, "MAPLE", min_hit=n//2, match_reply=first)


if __name__ == "__main__":
    main()
