"""Send an exact-length document through the installed Pi CLI and replay it on the same server."""
import argparse
import json
import os
import re
import secrets
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import time

from trial import CONTEXT_LENGTHS, ROOT

sys.path.insert(0, str(ROOT / "llm.asm/00-engine/tests"))
from bench_mlx_http import middle_fact
from recall_fixture import load_tokenizer, make_case, score


DEFAULT_AGENT_DIR = Path(os.environ.get("PI_CODING_AGENT_DIR", Path.home() / ".pi/agent")).expanduser()
MARKER = "Reply with just the integer 7."


def configure_trial_agent(directory, url, window=None):
    """Copy only the local Inkling provider into a disposable Pi agent directory."""
    provider = json.loads((DEFAULT_AGENT_DIR / "models.json").read_text())["providers"]["inkling-local"]
    model = next(m for m in provider["models"] if m["id"] == "inkling-mini")
    if window is not None:
        model["contextWindow"] = window
    provider["baseUrl"] = url + "/v1"
    (directory / "models.json").write_text(json.dumps({"providers": {"inkling-local": provider}}))
    # Assembly comparisons can take over 15 minutes before returning an HTTP body.
    (directory / "settings.json").write_text(json.dumps({
        "httpIdleTimeoutMs": 1_860_000, "compaction": {"reserveTokens": 4096}
    }))
    return model["contextWindow"]


def pi_command(effort, agent_dir, session=None, read_tool=False):
    cmd = ["pi", "--offline", "--agent-dir", str(agent_dir), "--no-context-files",
           *(["--tools", "read"] if read_tool else ["--no-tools"]), "--no-mcp", "--no-extensions", "--no-skills", "--mode", "json",
           "--thinking", effort, "--model", "inkling-local/inkling-mini",
           "--system-prompt", "Use the supplied archive to answer the question."]
    cmd.extend(["--session", str(session)] if session else ["--no-session"])
    return [*cmd, "-p"]


def ask(args, content, session=None):
    read_tool = getattr(args, "read_tool", False)
    cmd = pi_command(args.effort, args.agent_dir, session, read_tool)
    start = time.monotonic()
    proc = subprocess.run(cmd, input=content, cwd=getattr(args, "project", ROOT), text=True, capture_output=True, timeout=2100)
    read_results = []
    requests = []
    for line in proc.stdout.splitlines():
        event = json.loads(line)
        if event.get("type") == "tool_execution_end" and event.get("toolName") == "read" and not event.get("isError"):
            read_results.append(event.get("result", {}))
        message = event.get("message", {})
        if event.get("type") == "message_end" and message.get("role") == "assistant":
            usage = message["usage"]
            request = dict(prompt_tokens=usage["input"] + usage["cacheRead"] + usage["cacheWrite"],
                           cached_tokens=usage["cacheRead"], generated_tokens=usage["output"])
            requests.append(dict(**request, stop_reason=message["stopReason"],
                                 calls=[part["name"] for part in message["content"] if part["type"] == "toolCall"]))
            if read_tool and message["stopReason"] == "toolUse":
                continue
            if proc.returncode or message.get("thinkingLevel") != args.effort or message["stopReason"] not in ("stop", "length"):
                raise ValueError(f'Pi exited {proc.returncode} with {message["stopReason"]} at {message.get("thinkingLevel")} effort')
            return dict(reply="".join(part["text"] for part in message["content"] if part["type"] == "text"),
                        finish_reason=message["stopReason"], **request, wall_s=round(time.monotonic() - start, 3),
                        **({"requests": requests, "read_results": read_results} if read_tool else {}))
    raise RuntimeError(f"Pi returned no final assistant message (exit {proc.returncode})")


def archive_document(tok, tokens, seed, pi_marker_tokens):
    rendered = tok.apply_chat_template([dict(role="user", content=MARKER)], tokenize=False,
                                       add_generation_prompt=True, reasoning_effort="none")
    overhead = pi_marker_tokens - len(tok.encode(rendered, add_special_tokens=False))
    ids, expected = make_case(tok, tokens - overhead, seed, "inkling")
    text = tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    left, right = rendered.split(MARKER)
    if not text.startswith(left) or not text.endswith(right):
        raise ValueError("the tokenizer did not round-trip the fixture")
    return text[len(left):len(text) - len(right) if right else None], expected, overhead


def check_native_turns(report, server_log=None):
    """Score Pi turns against their actual HTTP requests, including intermediate tool calls."""
    fresh, tool, follow = (report[k] for k in ("fresh", "tool", "follow_up"))
    tokens = report["tokens"]
    cold = fresh["requests"][0]
    report["passed"] = (all(turn["correct"] for turn in (fresh, tool, follow))
                        and cold["prompt_tokens"] == tokens and cold["cached_tokens"] == 0
                        and all(req["prompt_tokens"] > tokens and req["cached_tokens"] >= tokens - 97
                                for turn in (tool, follow) for req in turn["requests"]))
    if server_log is None:
        return
    pattern = re.compile(r"prompt (\d+) tok \(cached (\d+), prefill ([\d.]+)s\) \| gen (\d+) tok "
                         r"\(([\d.]+) tok/s\).*?\| peak ([\d.]+) GB")
    rows = list(pattern.finditer(server_log))
    for turn in (fresh, tool, follow):
        for request in turn["requests"]:
            key = tuple(request[k] for k in ("prompt_tokens", "cached_tokens", "generated_tokens"))
            matches = [m for m in rows if tuple(int(m[i]) for i in (1, 2, 4)) == key]
            if len(matches) != 1:
                raise ValueError(f"could not identify unique native request {key} in server log")
            row, = matches
            request["server"] = dict(prefill_s=float(row[3]), decode_tokens_per_s=float(row[5]),
                                     mlx_peak_gb=float(row[6]))
        turn["server"] = turn["requests"][-1]["server"]
    fresh_tokens = cold["prompt_tokens"] - cold["cached_tokens"]
    report["fresh_input_tokens_per_s"] = round(fresh_tokens / cold["server"]["prefill_s"], 1)


def wait_for_unload(pid, timeout, directory, turn):
    """Observe the original model process and its relay across a real gap between Pi turns."""
    def snapshot(name):
        dest = directory / f"{turn}-{name}.json"
        subprocess.run([sys.executable, Path(__file__).with_name("service_memory.py"), "--pid", str(pid),
                        "--out", dest], check=True, stdout=subprocess.DEVNULL)
        return json.loads(dest.read_text())["last_gb"]

    started = time.monotonic()
    loaded = snapshot("loaded")
    # Poll just the model PID. Resolve the whole service again after the weights leave it.
    meter = runpy.run_path(str(ROOT / "bin/bench-memory.py"))
    lib = meter["native"]()
    while time.monotonic() - started < timeout:
        item = meter["sample"](lib, pid)
        if item is None:
            raise RuntimeError("Inkling exited during the idle interval")
        if loaded["mlx"] - item[0] / 1e9 >= 4:
            idle = snapshot("idle")
            if loaded["mlx"] - idle["mlx"] >= 4:
                return dict(loaded_gb=loaded, unloaded_gb=idle, observed_after_s=round(time.monotonic() - started, 3))
        time.sleep(0.2)
    raise RuntimeError(f"model footprint did not drop by 4 GB within {timeout}s after {turn}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tokens", type=int, choices=CONTEXT_LENGTHS, required=True)
    ap.add_argument("--effort", choices=("medium", "high"), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--agent-dir", type=Path, default=DEFAULT_AGENT_DIR, help="Pi configuration for this trial")
    ap.add_argument("--read-tool", action="store_true", help="exercise native Pi read and then resume the document in one session")
    ap.add_argument("--server-log", type=Path, help="cross-check usage and prefill time against the serving log")
    ap.add_argument("--idle-server-pid", type=int, help="observe removal of model weights after both document turns")
    ap.add_argument("--idle-wait", type=int, default=60, help="maximum seconds to observe each unload")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.idle_server_pid is not None and (args.idle_server_pid <= 0 or args.idle_wait <= 0):
        ap.error("idle measurements require a positive server PID and timeout")
    if args.read_tool and args.idle_server_pid:
        ap.error("--read-tool uses the native endpoint")
    if args.out.exists():
        ap.error("choose a fresh output filename")
    if not (args.agent_dir / "models.json").is_file():
        ap.error("run bin/install-pi-model first")
    report = dict(passed=False, effort=args.effort, seed=args.seed, tokens=args.tokens,
                  pi_version=subprocess.check_output(["pi", "--version"], text=True).strip())
    try:
        log_start = args.server_log.stat().st_size if args.server_log else None
        tok = load_tokenizer(ROOT / "models/inkling-5.4")
        # Pi's system message and current directory can change the request length.
        with tempfile.TemporaryDirectory(prefix="inkling-pi-context-") as directory:
            if args.read_tool:
                args.project = Path(directory)
            session = Path(directory) / "chat.jsonl"
            calibration = ask(args, MARKER)
            content, expected, extra = archive_document(tok, args.tokens, args.seed, calibration["prompt_tokens"])
            report.update(expected=expected, overhead_tokens=extra)
            fresh = report["fresh"] = ask(args, content, session)
            fresh["correct"] = fresh["finish_reason"] == "stop" and score(fresh["reply"], expected)
            if args.idle_server_pid is not None:
                report["after_fresh"] = wait_for_unload(args.idle_server_pid, args.idle_wait, Path(directory), "fresh")
            if args.read_tool:
                marker = secrets.token_hex(6)
                (args.project / "marker.txt").write_text(marker + "\n")
                tool = report["tool"] = ask(args, "Use the read tool on marker.txt. Reply with its exact contents.", session)
                tool["correct"] = tool["finish_reason"] == "stop" and marker == tool["reply"].strip() and marker in json.dumps(tool["read_results"])
            question, name = middle_fact(content)
            follow = report["follow_up"] = ask(args, question, session)
            follow.update(expected=name, correct=follow["finish_reason"] == "stop" and follow["reply"].strip(" .\n\t").casefold() == name.casefold())
            if args.idle_server_pid is not None:
                report["after_follow_up"] = wait_for_unload(args.idle_server_pid, args.idle_wait, Path(directory), "follow")
        if args.read_tool:
            log_text = None
            if args.server_log:
                with args.server_log.open("rb") as server_log:
                    server_log.seek(log_start)
                    log_text = server_log.read().decode(errors="replace")
            check_native_turns(report, log_text)
        else:
            report["passed"] = (fresh["correct"] and fresh["prompt_tokens"] == args.tokens and fresh["cached_tokens"] == 0
                                and follow["correct"] and follow["prompt_tokens"] > args.tokens
                                and follow["cached_tokens"] >= args.tokens - 97)
            replay = report["replay"] = ask(args, content)
            replay["correct"] = replay["finish_reason"] == "stop" and score(replay["reply"], expected)
            report["passed"] = (report["passed"] and replay["correct"] and replay["prompt_tokens"] == args.tokens
                                and replay["cached_tokens"] >= args.tokens - 97)
        if args.server_log and not args.read_tool:
            with args.server_log.open("rb") as server_log:
                server_log.seek(log_start)
                rows = [json.loads(line.removeprefix(b"Inkling ")) for line in server_log if line.startswith(b"Inkling {")]
            if len(rows) != 4:
                raise ValueError(f"expected calibration and three isolated requests in server log, found {len(rows)}")
            for client, server in zip((fresh, follow, replay), rows[1:], strict=True):
                client["server"] = {k: server[k] for k in ("prompt_s", "decode_tok_s", "thinking_tokens",
                                    "requested_output_tokens", "checkpoint_file_fallbacks")}
                if (server["prompt_tokens"], server["prompt_cached_tokens"]) != (client["prompt_tokens"], client["cached_tokens"]):
                    raise ValueError("Pi usage does not match the server counters")
                if server["requested_output_tokens"] != 8192 or server["checkpoint_file_fallbacks"] != 0:
                    raise ValueError("Pi output budget or file checkpoint check failed")
    except (KeyError, ValueError, RuntimeError, OSError, subprocess.SubprocessError) as error:
        report["passed"] = False
        report["error"] = str(error)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as file:
        json.dump(report, file, indent=2)
        file.write("\n")
    print(json.dumps(report))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
