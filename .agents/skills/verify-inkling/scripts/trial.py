#!/usr/bin/env python3
"""Run one isolated fresh document, its follow-up, and the memory/throughput gates."""
import argparse
import contextlib
import hashlib
import json
from importlib import metadata
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[4]
PY = ROOT / ".venv/bin/python"
TESTS = ROOT / "llm.asm/00-engine/tests"


def get_models(url):
    with urllib.request.urlopen(url + "/v1/models", timeout=2) as response:
        return [m["id"] for m in json.load(response)["data"]]


def warmup(url):
    payload = {"model": "inkling-mini", "messages": [{"role": "user", "content": "Reply with one word: Paris."}],
               "reasoning_effort": "none", "temperature": 0, "max_tokens": 256}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as response:
        result = json.load(response)
    if not result["choices"][0]["message"]["content"].strip():
        raise RuntimeError("warm-up returned no visible content")


@contextlib.contextmanager
def server(step, prefix_mb, allocator_mb, log, port):
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(("127.0.0.1", port))
        port = probe.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    env = dict(os.environ, INKLING_PORT=str(port), LAMQ_GLOBAL_KV="q4")
    proc = subprocess.Popen([ROOT / "bin/serve", "--prefill-step", str(step),
                             "--inkling-prefix-cache-mb", str(prefix_mb), "--mlx-cache-mb", str(allocator_mb)],
                            cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        for _ in range(180):
            if proc.poll() is not None:
                raise RuntimeError(f"server exited with status {proc.returncode}")
            try:
                if get_models(url) == ["inkling-mini"]:
                    break
            except (OSError, urllib.error.URLError):
                pass
            time.sleep(0.5)
        else:
            raise TimeoutError("Inkling failed to advertise its model")
        warmup(url)
        yield proc.pid, url
    finally:
        if proc.poll() is None:
            proc.terminate()
        proc.wait(timeout=30)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-tokens", type=int, default=2048, choices=range(1,8193), metavar="1..8192")
    ap.add_argument("--port", type=int, default=0, help="an unused loopback port; default picks one")
    ap.add_argument("--tokens", type=int, choices=(4096, 16384, 32768, 65536), default=16384)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--effort", choices=("medium", "high"), default="high")
    ap.add_argument("--prefix-mb", type=int, default=1024)
    ap.add_argument("--allocator-mb", type=int, default=128)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        ap.error("choose a fresh output filename")
    if args.step <= 0 or args.prefix_mb <= 0 or args.allocator_mb < 0:
        ap.error("invalid chunk size or memory budget")
    model = Path(os.environ.get("INKLING_WEIGHTS", ROOT / "models/inkling-5.4")).resolve()
    report = dict(passed=False, effort=args.effort, seed=args.seed, tokens=args.tokens, step=args.step,
                  output_tokens=args.output_tokens, prefix_mb=args.prefix_mb, allocator_mb=args.allocator_mb, global_kv="q4", model=model.name,
                  commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,text=True).strip())
    report["platform"] = {
        "chip": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
        "ram_bytes": int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True)),
        "macos": subprocess.check_output(["sw_vers", "-productVersion"], text=True).strip(),
        "power": subprocess.check_output(["pmset", "-g", "batt"], text=True).splitlines()[0],
        "mlx": metadata.version("mlx"),
    }
    files = ("bin/serve", "llm.asm/00-engine/runtime/mlx/adapter.py", "llm.asm/00-engine/runtime/mlx/inkling_cache.py",
             "llm.asm/00-engine/runtime/http-server/build/asm-llm-server-long")
    report["source_sha256"] = {f: hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryFile(mode="w+") as log:
            with server(args.step, args.prefix_mb, args.allocator_mb, log, args.port) as (pid, url):
                cmd = [PY, TESTS / "bench_mlx_http.py", "--family", "inkling", "--model", model,
                       "--url", url, "--model-id", "inkling-mini", "--prompt-tokens", str(args.tokens),
                       "--seed", str(args.seed), "--effort", args.effort, "--max-tokens", str(args.output_tokens), "--follow-up"]
                raw = subprocess.check_output([PY, ROOT / "bin/bench-memory.py", "--pid", str(pid), "--", *cmd],
                                              cwd=ROOT, text=True)
                run = json.loads(raw)
                report["memory"] = {k: run[k] for k in ("idle_gb", "peak_gb", "end_gb", "samples", "worst_pressure")}
                case = report["response"] = run["benchmark"]
            log.seek(0)
            rows = [json.loads(line[8:]) for line in log if line.startswith("Inkling {")]
            fresh, follow = report["runtime"] = rows[-2:]
            if fresh["prompt_tokens"] != args.tokens or follow["prompt_tokens"] != case["follow_up"]["usage"]["prompt_tokens"]:
                raise RuntimeError("runtime timings do not match both client requests")
            rate = report["fresh_input_tok_s"] = args.tokens / fresh["prompt_s"]
            report["passed"] = bool(case["correct"] and case["follow_up"]["correct"] and rate >= 100
                                    and fresh["prompt_cached_tokens"] == 0 and follow["prompt_cached_tokens"] > 0
                                    and run["worst_pressure"]["level"] == 1)
    except Exception as error:
        report["error"] = str(error)
    finally:
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("passed", "fresh_input_tok_s", "memory", "error") if k in report}))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
