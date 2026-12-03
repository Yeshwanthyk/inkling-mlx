"""Measure exact-length recall through the NASM chat and SSE endpoint."""
import argparse
from collections import Counter
import json
import re
import time

from e2e_serve import http_sse
from recall_fixture import load_tokenizer, make_case, score


def request(args, tok, messages, expected_tokens):
    payload = dict(model=args.model_id or args.model, messages=messages, temperature=0, max_tokens=args.max_tokens,
                   stream=True, stream_options=dict(include_usage=True))
    if args.family == "inkling":
        payload["reasoning_effort"] = args.effort
    marks = []
    start = time.perf_counter()
    text, usage = http_sse(args.url.rstrip("/") + "/v1/chat/completions", payload, timeout=1800,
                           on_content=lambda: marks.append(time.perf_counter()))
    wall = time.perf_counter() - start
    if not usage or usage["prompt_tokens"] != expected_tokens:
        raise ValueError(f"server token accounting mismatch: {usage}, expected {expected_tokens}")
    n = usage["completion_tokens"]
    visible = len(tok.encode(text, add_special_tokens=False))
    interval = marks[-1] - marks[0] if len(marks) > 1 else 0
    return dict(family=args.family, seed=args.seed, usage=usage, reply=text, wall_s=wall,
                bytes=len(json.dumps(payload).encode()), ttft_s=marks[0]-start if marks else None,
                events=len(marks), visible_tokens=visible, total_tokens_per_s=n/wall,
                visible_tokens_per_s=(visible-1)/interval if interval and visible > 1 else None,
                decode_tokens_per_s=(n-1)/interval if interval and len(marks) == n else None)


def middle_fact(content):
    """Choose a unique archive entry near the center of the document."""
    records = list(re.finditer(r"Archive entry (\d{5}): ([A-Za-z]+ [A-Za-z]+) recorded", content))
    frequencies = Counter(m[1] for m in records)
    match = min((m for m in records if frequencies[m[1]] == 1),
                key=lambda m: abs(m.start() - len(content) // 2))
    question = f"Who recorded the cycles in archive entry {match[1]}? Reply with just the person's full name."
    return question, match[2]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="Local tokenizer directory and served model ID")
    ap.add_argument("--model-id", help="Public model ID if different from tokenizer path")
    ap.add_argument("--family", choices=("qwen", "inkling"), default="qwen")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--prompt-tokens", type=int, required=True)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--max-tokens", type=int)
    ap.add_argument("--effort", choices=("none", "medium", "high"), default="high")
    ap.add_argument("--follow-up", action="store_true", help="Ask about an ordinary named record in turn two")
    args = ap.parse_args()
    if args.max_tokens is None:
        args.max_tokens = 2048 if args.family == "inkling" else 96
    if args.follow_up and args.prompt_tokens < 4096:
        ap.error("--follow-up needs a long record (at least 4096 prompt tokens)")
    tok = load_tokenizer(args.model)
    sentinel = "CONTENT-HERE"
    placeholder = [{"role": "user", "content": sentinel}]
    options = {"reasoning_effort": args.effort} if args.family == "inkling" else {"enable_thinking": False}
    original = {"reasoning_effort": "none"} if args.family == "inkling" else options

    def render(messages, template_options=options):
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **template_options)

    def count(text):
        return len(tok.encode(text, add_special_tokens=False))

    # The fixture builds its filler with the original template. Account for the
    # selected effort marker before filling, then verify the real request length.
    overhead = count(render(placeholder)) - count(render(placeholder, original))
    ids, expected = make_case(tok, args.prompt_tokens - overhead, args.seed, args.family)
    rendered = tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    left, right = render(placeholder, original).split(sentinel)
    if not rendered.startswith(left) or not rendered.endswith(right):
        raise ValueError("fixture does not round-trip through this chat template")
    content = rendered[len(left):len(rendered)-len(right) if right else None]
    messages = [{"role": "user", "content": content}]
    if count(render(messages)) != args.prompt_tokens:
        raise ValueError("selected template produced the wrong context length")
    row = request(args, tok, messages, args.prompt_tokens)
    row["reasoning_effort"] = args.effort if args.family == "inkling" else None
    row.update(correct=score(row["reply"], expected), expected=expected)
    if args.follow_up:
        # The first answer contains only passkeys. This fact must come from the original document.
        question, name = middle_fact(content)
        messages += [{"role": "assistant", "content": row["reply"]}, {"role": "user", "content": question}]
        n = len(tok.encode(render(messages), add_special_tokens=False))
        follow = request(args, tok, messages, n)
        follow.update(question=question, expected=name,
                      correct=follow["reply"].strip(" .\n\t").casefold() == name.casefold())
        row["follow_up"] = follow
    print(json.dumps(row))


if __name__ == "__main__":
    main()
