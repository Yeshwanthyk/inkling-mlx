"""Send an exact-length document through the installed Pi CLI and replay it on the same server."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from trial import ROOT

sys.path.insert(0, str(ROOT / "llm.asm/00-engine/tests"))
from bench_mlx_http import middle_fact
from recall_fixture import load_tokenizer, make_case, score


def ask(args, content, session=None):
    cmd = ["pi", "--offline", "--agent-dir", str(ROOT / ".local/pi-long"), "--no-context-files",
           "--no-tools", "--no-mcp", "--no-extensions", "--no-skills", "--mode", "json",
           "--thinking", args.effort, "--model", "inkling-local/inkling-mini",
           "--system-prompt", "Use the supplied archive to answer the question."]
    cmd.extend(["--session", str(session)] if session else ["--no-session"])
    cmd.append("-p")
    start = time.monotonic()
    proc = subprocess.run(cmd, input=content, cwd=ROOT, text=True, capture_output=True, timeout=2100)
    for line in proc.stdout.splitlines():
        event = json.loads(line)
        message = event.get("message", {})
        if event.get("type") == "message_end" and message.get("role") == "assistant":
            if proc.returncode or message["stopReason"] != "stop" or message.get("thinkingLevel") != args.effort:
                raise ValueError(f'Pi exited {proc.returncode} with {message["stopReason"]} at {message.get("thinkingLevel")} effort')
            usage = message["usage"]
            return dict(reply="".join(part["text"] for part in message["content"] if part["type"] == "text"),
                        prompt_tokens=usage["input"] + usage["cacheRead"] + usage["cacheWrite"],
                        cached_tokens=usage["cacheRead"], generated_tokens=usage["output"],
                        wall_s=round(time.monotonic() - start, 3))
    raise RuntimeError(f"Pi returned no final assistant message (exit {proc.returncode})")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tokens", type=int, choices=(4096, 16384, 65536, 98304, 131072), required=True)
    ap.add_argument("--effort", choices=("medium", "high"), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        ap.error("choose a fresh output filename")
    if not (ROOT / ".local/pi-long/models.json").exists():
        ap.error("run bin/install-pi-model --long-chat first")
    report = dict(passed=False, effort=args.effort, seed=args.seed, tokens=args.tokens,
                  pi_version=subprocess.check_output(["pi", "--version"], text=True).strip())
    try:
        tok = load_tokenizer(ROOT / "models/inkling-5.4")
        marker = "Reply with just the integer 7."
        rendered = tok.apply_chat_template([dict(role="user", content=marker)], tokenize=False,
                                           add_generation_prompt=True, reasoning_effort="none")
        # Pi may add a system message and working directory. Measure its overhead on today's client.
        calibration = ask(args, marker)
        extra = calibration["prompt_tokens"] - len(tok.encode(rendered, add_special_tokens=False))
        ids, expected = make_case(tok, args.tokens - extra, args.seed, "inkling")
        text = tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        left, right = rendered.split(marker)
        if not text.startswith(left) or not text.endswith(right):
            raise ValueError("the tokenizer did not round-trip the fixture")
        content = text[len(left):len(text) - len(right) if right else None]
        report.update(expected=expected, overhead_tokens=extra)
        with tempfile.TemporaryDirectory(prefix="inkling-pi-context-") as directory:
            session = Path(directory) / "chat.jsonl"
            fresh = report["fresh"] = ask(args, content, session)
            fresh["correct"] = score(fresh["reply"], expected)
            question, name = middle_fact(content)
            follow = report["follow_up"] = ask(args, question, session)
            follow.update(expected=name, correct=follow["reply"].strip(" .\n\t").casefold() == name.casefold())
        replay = report["replay"] = ask(args, content)
        replay["correct"] = score(replay["reply"], expected)
        report["passed"] = (all(row["correct"] and row["prompt_tokens"] == args.tokens for row in (fresh, replay))
                            and fresh["cached_tokens"] == 0 and follow["correct"] and follow["prompt_tokens"] > args.tokens
                            and min(follow["cached_tokens"], replay["cached_tokens"]) >= args.tokens - 97)
    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as error:
        report["error"] = str(error)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as file:
        json.dump(report, file, indent=2)
        file.write("\n")
    print(json.dumps(report))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
