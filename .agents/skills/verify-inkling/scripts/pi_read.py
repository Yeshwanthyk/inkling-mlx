"""Prove the local Pi model can read an unknown file through its native tool server."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import uuid


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        ap.error("choose a fresh output file")

    with tempfile.TemporaryDirectory(prefix="inkling-pi-") as directory:
        marker = "inkling-" + uuid.uuid4().hex[:10]
        fact = Path(directory) / "fact.txt"
        fact.write_text("Release marker " + marker + "\n")
        cmd = ["pi", "--no-session", "--no-extensions", "--no-mcp", "--no-context-files",
               "--no-skills", "--tools", "read", "--model", "inkling-local/inkling-mini",
               "--thinking", "high", "--mode", "json", "--system-prompt",
               "Use the read tool when a file is requested. Give the requested final value only.",
               "-p", f"Use the read tool to read {fact}. What is the release marker?"]
        proc = subprocess.run(cmd, cwd=directory, capture_output=True, text=True, timeout=320)

    called = read_ok = False
    final = ""
    for line in proc.stdout.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        kind = event.get("type")
        if event.get("toolName") == "read":
            if kind == "tool_execution_start":
                called = True
            if kind == "tool_execution_end" and not event.get("isError"):
                read_ok |= marker in json.dumps(event.get("result"))
        message = event.get("message", {})
        if kind == "message_end" and message.get("role") == "assistant":
            final = "".join(item.get("text", "") for item in message.get("content", [])
                            if item.get("type") == "text")
    answered = marker in final
    report = dict(exit_code=proc.returncode, read_tool_called=called, tool_returned_marker=read_ok,
                  answer_contains_marker=answered, passed=proc.returncode == 0 and called and read_ok and answered)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
