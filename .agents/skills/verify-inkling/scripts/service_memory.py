"""Sample simultaneous macOS charges for MLX, its SSH relay, Lima and the actual guest."""
import argparse
import json
from pathlib import Path
import runpy
import subprocess
import time

ROOT = Path(__file__).resolve().parents[4]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pid", type=int, required=True, help="PID of the assembly launcher's native serve.py")
    ap.add_argument("--watch", action="store_true", help="sample until that MLX process exits")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        ap.error("choose a fresh output filename")
    guest = Path.home() / ".lima/llm-asm-mlx"
    cmd = subprocess.check_output(["ps", "-p", str(args.pid), "-o", "command="], text=True)
    if str(ROOT / "llm.asm/00-engine/runtime/mlx/serve.py") not in cmd:
        ap.error("PID must belong to this checkout's assembly launcher")
    # Identify the VZ XPC helper by its open guest disk. Lima's vz.pid is its host agent.
    vm = subprocess.check_output(["lsof", "-t", str(guest / "disk")], text=True).split()
    relay = subprocess.check_output(["pgrep", "-P", str(args.pid), "-x", "ssh"], text=True).split()
    if len(vm) != 1 or len(relay) != 1:
        ap.error("expected one guest disk owner and one SSH relay")
    pids = dict(mlx=args.pid, vm=int(vm[0]), lima=int((guest / "ha.pid").read_text()), ssh=int(relay[0]))
    sampler = runpy.run_path(str(ROOT / "bin/bench-memory.py"))
    lib = sampler["native"]()
    first = last = peak = None
    count = 0
    worst_pressure = 0
    while True:
        readings = {k: sampler["sample"](lib, v) for k, v in pids.items()}
        if any(v is None for v in readings.values()):
            break
        last = {k: round(v[0] / 1e9, 4) for k, v in readings.items()}
        last["total"] = round(sum(v[0] for v in readings.values()) / 1e9, 4)
        if first is None:
            first = last
        if peak is None or last["total"] > peak["total"]:
            peak = last
        worst_pressure = max(worst_pressure, *(value[1] for value in readings.values()))
        count += 1
        if not args.watch:
            break
        time.sleep(0.2)
    if not count:
        raise SystemExit("no simultaneous samples")
    report = dict(sample_period_s=0.2 if args.watch else None, samples=count, worst_pressure_level=worst_pressure, first_gb=first,
                  peak_gb=peak, last_gb=last, unit="decimal GB", scope="Mac process footprints charged to the service")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        print(json.dumps(report, indent=2), file=f)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
