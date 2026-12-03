#!/usr/bin/env python3
"""Run one isolated fresh document, its follow-up, and the memory/throughput gates."""
import argparse
import contextlib
import hashlib
import json
from importlib import metadata, util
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
CONTEXT_LENGTHS = (4096, 16384, 32768, 65536, 98304, 131072, 163840)


def prefix_budget_mb(tokens, override):
    """Keep enough room for one long file checkpoint while preserving shorter-context controls."""
    if override is not None:
        return override
    return {98304: 1280, 131072: 1536, 163840: 1792}.get(tokens, 1024)


def profile_identity(model, malloc_space_efficient=None):
    files = ("bin/serve", "llm.asm/00-engine/runtime/mlx/serve.py", "llm.asm/00-engine/runtime/mlx/adapter.py",
             "llm.asm/00-engine/runtime/mlx/inkling_cache.py", "llm.asm/00-engine/runtime/http-server/build/asm-llm-server-long")
    runtime = Path(util.find_spec("runtime_mlx").origin).parent
    runtime_files = ("inkling/model.py", "inkling/generate.py", "inkling/fast_kernels.py", "inkling/batch.py")
    malloc_policy = os.environ.get("MallocSpaceEfficient", "unset") if malloc_space_efficient is None else str(malloc_space_efficient)
    return dict(mac_malloc_space_efficient=malloc_policy,
                runtime_sha256={name: hashlib.sha256((runtime / name).read_bytes()).hexdigest()
                                for name in runtime_files},
                source_sha256={f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in files},
                model_manifest_sha256=hashlib.sha256((model / "manifest.json").read_bytes()).hexdigest())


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
def server(step, prefix_mb, allocator_mb, log, port, storage, memory_mb=None, malloc_space_efficient=None, idle_seconds=None, disk_mb=None):
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(("127.0.0.1", port))
        port = probe.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    env = dict(os.environ, INKLING_PORT=str(port), LAMQ_GLOBAL_KV="q4")
    if malloc_space_efficient is not None:
        env["MallocSpaceEfficient"] = str(malloc_space_efficient)
    cmd = [ROOT / "bin/serve", "--prefill-step", str(step), "--inkling-prefix-cache-mb", str(prefix_mb),
           "--mlx-cache-mb", str(allocator_mb)]
    if disk_mb is not None:
        cmd.extend(["--inkling-prefix-disk-mb", str(disk_mb)])
    if idle_seconds is not None:
        cmd.extend(["--inkling-idle-seconds", str(idle_seconds)])
    if memory_mb is not None:
        cmd.extend(["--mlx-memory-mb", str(memory_mb)])
    if storage is not None:
        cmd.extend(["--inkling-prefix-storage", storage])
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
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


def measure(args, pid, url, model, output_tokens, follow_up):
    cmd = [PY, TESTS / "bench_mlx_http.py", "--family", "inkling", "--model", model,
           "--url", url, "--model-id", "inkling-mini", "--prompt-tokens", str(args.tokens),
           "--seed", str(args.seed), "--effort", args.effort, "--max-tokens", str(output_tokens)]
    if follow_up:
        cmd.append("--follow-up")
    raw = subprocess.check_output([PY, ROOT / "bin/bench-memory.py", "--pid", str(pid), "--", *cmd],
                                  cwd=ROOT, text=True)
    run = json.loads(raw)
    memory = {k: run[k] for k in ("idle_gb", "peak_gb", "end_gb", "samples", "worst_pressure", "pressure_samples")}
    return run["benchmark"], memory


def prefix_hit(response, stats, minimum):
    reported = response["usage"]["prompt_tokens_details"]["cached_tokens"]
    return minimum <= reported < stats["prompt_tokens"] and reported == stats["prompt_cached_tokens"]


def finish_service_sample(proc, path, report):
    try:
        status = proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        raise RuntimeError("service sampler did not stop after the owned server exited")
    if status != 0:
        raise RuntimeError(f"service sampler exited with status {status}")
    report["service_memory"] = json.loads(path.read_text())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--malloc-space-efficient", type=int, choices=(0, 1), help="macOS libmalloc policy for the server process")
    ap.add_argument("--output-tokens", type=int, default=2048, choices=range(1,8193), metavar="1..8192")
    ap.add_argument("--retry-output-tokens", type=int, choices=range(1, 8193), metavar="1..8192",
                    help="replay the original document after its follow-up with this output allowance")
    ap.add_argument("--service-memory", action="store_true", help="also sample MLX, the HTTP VM, Lima and SSH together")
    ap.add_argument("--port", type=int, default=0, help="an unused loopback port; default picks one")
    ap.add_argument("--tokens", type=int, choices=CONTEXT_LENGTHS, default=16384)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--effort", choices=("medium", "high"), default="high")
    ap.add_argument("--storage", choices=("memory", "temporary-file"), help="default follows bin/serve")
    ap.add_argument("--prefix-mb", type=int, help="checkpoint budget in decimal MB (160K: 1792, 128K: 1536, 96K: 1280, shorter: 1024)")
    ap.add_argument("--memory-mb", type=int, help="set the optional MLX scheduling guideline in decimal MB")
    ap.add_argument("--allocator-mb", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.prefix_mb = prefix_budget_mb(args.tokens, args.prefix_mb)
    if args.out.exists():
        ap.error("choose a fresh output filename")
    if args.step <= 0 or args.prefix_mb <= 0 or args.allocator_mb < 0:
        ap.error("invalid chunk size or memory budget")
    if args.memory_mb is not None and args.memory_mb <= 0:
        ap.error("--memory-mb must be positive")
    model = Path(os.environ.get("INKLING_WEIGHTS", ROOT / "models/inkling-5.4")).resolve()
    report = dict(passed=False, effort=args.effort, seed=args.seed, tokens=args.tokens, step=args.step,
                  output_tokens=args.output_tokens, prefix_mb=args.prefix_mb, allocator_mb=args.allocator_mb, global_kv="q4", model=model.name,
                  commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,text=True).strip())
    if args.memory_mb is not None:
        report["memory_mb"] = args.memory_mb
    report["platform"] = {
        "chip": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
        "ram_bytes": int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True)),
        "macos": subprocess.check_output(["sw_vers", "-productVersion"], text=True).strip(),
        "power": subprocess.check_output(["pmset", "-g", "batt"], text=True).splitlines()[0],
        "mlx": metadata.version("mlx"),
    }
    report.update(profile_identity(model, args.malloc_space_efficient))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory() as folder, contextlib.ExitStack() as cleanup, tempfile.TemporaryFile(mode="w+") as log:
            with server(args.step, args.prefix_mb, args.allocator_mb, log, args.port, args.storage, args.memory_mb, args.malloc_space_efficient) as (pid, url):
                if args.service_memory:
                    group_file = Path(folder) / "service.json"
                    watcher = subprocess.Popen([PY, Path(__file__).with_name("service_memory.py"), "--pid", str(pid),
                                                "--watch", "--out", group_file], stdout=subprocess.DEVNULL)
                    cleanup.callback(finish_service_sample, watcher, group_file, report)
                case, memory = measure(args, pid, url, model, args.output_tokens, True)
                report.update(response=case, memory=memory)
                if args.retry_output_tokens:
                    retry, retry_memory = measure(args, pid, url, model, args.retry_output_tokens, False)
                    report["retry"] = dict(output_tokens=args.retry_output_tokens, response=retry, memory=retry_memory)
            log.seek(0)
            rows = [json.loads(line[8:]) for line in log if line.startswith("Inkling {")]
            # A hit on the short chat template alone would look fast in token accounting
            # while replaying the whole document. Allow the editable tail and one chunk.
            minimum = report["minimum_reused_tokens"] = max(1, args.tokens - args.step - 33)
            if args.retry_output_tokens:
                retry_stats = report["retry"]["runtime"] = rows.pop()
                report["retry"]["passed"] = bool(retry["correct"] and retry_stats["prompt_tokens"] == args.tokens
                        and prefix_hit(retry, retry_stats, minimum) and retry_memory["worst_pressure"]["level"] == 1)
            fresh, follow = report["runtime"] = rows[-2:]
            if fresh["prompt_tokens"] != args.tokens or follow["prompt_tokens"] != case["follow_up"]["usage"]["prompt_tokens"]:
                raise RuntimeError("runtime timings do not match both client requests")
            storage = report["storage"] = fresh["prefix_storage"]
            if args.storage is not None and storage != args.storage:
                raise RuntimeError("the running endpoint used a different cache storage setting")
            stored = storage == "memory" or (follow["retained_file_bytes"] > 0 and follow["checkpoint_file_fallbacks"] == 0)
            rate = report["fresh_input_tok_s"] = args.tokens / fresh["prompt_s"]
            report["passed"] = bool(case["correct"] and case["follow_up"]["correct"] and rate >= 100
                                    and fresh["prompt_cached_tokens"] == case["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
                                    and prefix_hit(case["follow_up"], follow, minimum)
                                    and stored and memory["worst_pressure"]["level"] == 1
                                    and (not args.retry_output_tokens or report["retry"]["passed"]))
    except Exception as error:
        report["error"] = str(error)
    finally:
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("passed", "fresh_input_tok_s", "memory", "error") if k in report}))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
