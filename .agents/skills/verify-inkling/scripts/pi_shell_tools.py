"""Check Pi's read, ls, grep, find, and bash against unknown values in a disposable client project."""
import argparse
import json
from pathlib import Path
import secrets
import subprocess
import tempfile


def drive(directory, tool, prompt, expected, effort):
    cmd = ["pi", "--model", "inkling-local/inkling-mini", "--thinking", effort,
           "--tools", "read,ls,grep,find,bash", "--no-mcp", "--no-extensions", "--no-context-files",
           "--no-skills", "--no-session", "--mode", "json", "-p", prompt]
    run = subprocess.run(cmd, cwd=directory, capture_output=True, text=True, timeout=180)
    calls, seen, final = [], False, ""
    for line in run.stdout.splitlines():
        event = json.loads(line)
        if event.get("type") == "tool_execution_end":
            name = event.get("toolName")
            calls.append(name)
            if name == tool and not event.get("isError") and expected in json.dumps(event.get("result")):
                seen = True
        message = event.get("message", {})
        if event.get("type") == "message_end" and message.get("role") == "assistant":
            final = "".join(v["text"] for v in message["content"] if v.get("type") == "text").strip()
    return dict(tool=tool, called=calls, expected=expected, reply=final,
                tool_returned_value=seen, passed=(run.returncode == 0 and seen and expected in final))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--effort", choices=("medium", "high"), default="medium")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a fresh output file")
    rows = []
    with tempfile.TemporaryDirectory(prefix="inkling-tools-") as tmp:
        directory = Path(tmp)
        name = "ledger-" + secrets.token_hex(4) + ".txt"
        marker = "release-" + secrets.token_hex(5)
        count = 1000 + secrets.randbelow(7000)
        (directory / name).write_text("Release marker " + marker + "\n")
        (directory / "sample.bin").write_bytes(b"x" * count)
        nested = directory / "notes"
        nested.mkdir()
        report_name = "checks-" + secrets.token_hex(4) + ".log"
        (nested / report_name).write_text("complete\n")
        for tool, prompt, value in [
            ("ls", "Use the ls tool on the current directory. Reply with the exact filename starting with ledger-.", name),
            ("grep", "Use the grep tool to search this directory for 'Release marker'. Reply with the value after those words.", marker),
            ("find", "Use the find tool with pattern **/*.log in this project. Reply with the filename.", report_name),
            ("read", f"Use the read tool on {name}. Reply with the exact release marker in the file.", marker),
            ("bash", "Use the bash tool to run wc -c < sample.bin. Report just the resulting byte count.", str(count)),
        ]:
            try:
                rows.append(drive(directory, tool, prompt, value, args.effort))
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                rows.append(dict(tool=tool, passed=False, error=str(exc)))
    report = dict(passed=all(row["passed"] for row in rows), effort=args.effort,
                  pi_version=subprocess.check_output(["pi","--version"],text=True).strip(), rows=rows)
    with args.out.open("x") as f:
        print(json.dumps(report, indent=2), file=f)
    print(json.dumps(report))
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
