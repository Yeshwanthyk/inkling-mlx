"""Measure an isolated Pi conversation and the complete assembly service on one GPU run."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import tempfile

from pi_context import configure_trial_agent
from trial import CONTEXT_LENGTHS, PY, ROOT, finish_service_sample, prefix_budget_mb, profile_identity, server


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tokens", type=int, choices=CONTEXT_LENGTHS, required=True)
    ap.add_argument("--effort", choices=("medium", "high"), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--malloc-space-efficient", type=int, choices=(0, 1), help="macOS libmalloc policy for the server process")
    ap.add_argument("--window", type=int, required=True, help="Pi's character-based context estimate window")
    ap.add_argument("--idle-seconds", type=int, help="release idle weights and verify a reload before both subsequent Pi turns")
    ap.add_argument("--prefix-mb", type=int, help="decimal MB available for exact checkpoint retention")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        ap.error("choose a fresh output filename")
    if args.idle_seconds is not None and args.idle_seconds < 3:
        ap.error("allow at least three seconds to sample the loaded process after Pi exits")
    if args.window < args.tokens + 8192 or (args.prefix_mb is not None and args.prefix_mb <= 0):
        ap.error("allow room for a full reply and a positive cache budget")
    weights = (ROOT / "models/inkling-5.4").resolve()
    if Path(os.environ.get("INKLING_WEIGHTS", weights)).resolve() != weights:
        ap.error("Pi trial uses the pinned Inkling 5.4 GB tokenizer and weights")
    budget = prefix_budget_mb(args.tokens, args.prefix_mb)
    report = dict(passed=False, tokens=args.tokens, seed=args.seed, effort=args.effort,
                  window=args.window, prefix_mb=budget, step=64, allocator_mb=0, global_kv="q4", **profile_identity(weights, args.malloc_space_efficient))
    if args.idle_seconds is not None:
        report["idle_seconds"] = args.idle_seconds
    scripts = Path(__file__).resolve().parent
    args.out.parent.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(prefix="inkling-pi-trial-") as tmp, ExitStack() as cleanup:
            folder = Path(tmp)
            log_path = folder / "server.log"
            with log_path.open("w") as log, server(64, budget, 0, log, 0, "temporary-file", malloc_space_efficient=args.malloc_space_efficient, idle_seconds=args.idle_seconds) as (pid, url):
                # The sampler finishes as soon as the owned model process closes.
                memory_path = folder / "service.json"
                watcher = subprocess.Popen([PY, scripts / "service_memory.py", "--watch", "--pid", str(pid),
                                            "--out", memory_path], stdout=subprocess.DEVNULL)
                cleanup.callback(finish_service_sample, watcher, memory_path, report)
                configure_trial_agent(folder, url, args.window)
                command = [PY, scripts / "pi_context.py", "--tokens", str(args.tokens), "--effort", args.effort,
                           "--seed", str(args.seed), "--agent-dir", folder, "--server-log", log_path,
                           "--out", folder / "conversation.json"]
                if args.idle_seconds is not None:
                    command.extend(["--idle-server-pid", str(pid), "--idle-wait", str(args.idle_seconds + 30)])
                proc = subprocess.run([PY, ROOT / "bin/bench-memory.py", "--pid", str(pid), "--", *command],
                                      cwd=ROOT, text=True, stdout=subprocess.PIPE)
                samples = json.loads(proc.stdout)
                report["conversation"] = pi = samples["benchmark"]
                report["model_memory"] = {k: samples[k] for k in
                                          ("idle_gb", "end_gb", "peak_gb", "worst_pressure", "pressure_samples", "samples")}
                if proc.returncode or not samples["ok"] or not pi["passed"]:
                    raise RuntimeError(f"Pi conversation failed: {(pi or {}).get('error', proc.returncode)}")
                rate = report["fresh_input_tok_s"] = args.tokens / pi["fresh"]["server"]["prompt_s"]
                rows = [json.loads(line[8:]) for line in log_path.read_text().splitlines() if line.startswith("Inkling {")]
                cold, follow, replay = rows[-3:]
                report["checkpoints"] = [{k: row[k] for k in ("prefix_storage", "retained_file_bytes",
                                          "checkpoint_bytes_written", "checkpoint_file_fallbacks")} for row in rows[-3:]]
                one_write = cold["checkpoint_bytes_written"] == follow["checkpoint_bytes_written"] == replay["checkpoint_bytes_written"]
                file_ok = all(row["prefix_storage"] == "temporary-file" and row["retained_file_bytes"] > 0
                              and row["checkpoint_file_fallbacks"] == 0 for row in (cold, follow, replay))
                report["passed"] = bool(file_ok and one_write and rate >= 100 and samples["worst_pressure"]["level"] == 1)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        report.update(passed=False, error=str(error))
    with args.out.open("x") as output:
        print(json.dumps(report, indent=2), file=output)
    print(json.dumps({k: report[k] for k in ("passed", "fresh_input_tok_s", "service_memory", "error") if k in report}))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
