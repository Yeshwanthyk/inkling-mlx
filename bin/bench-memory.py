#!/usr/bin/env python3
"""Run one benchmark command and record the monitored process's footprint and macOS pressure.

Usage: bench-memory.py [--pid PID] [--sample-period S] -- COMMAND [ARGS...]

Samples the command's own process, or PID when given, from just before the command starts until
it exits; peak is the highest sampled footprint, and a --pid sample taken before the command
starts is the idle baseline. Prints one JSON record on stdout: this wrapper's fields plus the
command's own JSON. The monitored PID is never signalled, only the command this wrapper starts.
"""
import argparse
from collections import Counter
import ctypes
import json
import subprocess
import sys
import tempfile
import time

RUSAGE_INFO_V2 = 2
FIELDS = 20
PHYS_FOOTPRINT = 9  # ri_phys_footprint in the rusage_info_v2 word array, checked against `vmmap -summary`
PRESSURE = {1: "normal", 2: "warning", 4: "critical"}


def native():
    """Bind libSystem with real argument types: int32 pid, 20-word info struct, name-based sysctl."""
    lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
    lib.proc_pid_rusage.argtypes = (ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p)
    lib.proc_pid_rusage.restype = ctypes.c_int
    lib.sysctlbyname.argtypes = (ctypes.c_char_p, ctypes.c_void_p,
                                 ctypes.POINTER(ctypes.c_size_t), ctypes.c_void_p, ctypes.c_size_t)
    lib.sysctlbyname.restype = ctypes.c_int
    return lib


def sample(lib, pid):
    """Physical footprint in bytes and machine pressure level, or None once the process is gone."""
    info = (ctypes.c_uint64 * FIELDS)()
    if lib.proc_pid_rusage(pid, RUSAGE_INFO_V2, ctypes.byref(info)) != 0:
        return None
    level = ctypes.c_int32()
    size = ctypes.c_size_t(ctypes.sizeof(level))
    if lib.sysctlbyname(b"kern.memorystatus_vm_pressure_level", ctypes.byref(level),
                        ctypes.byref(size), None, 0) != 0:
        raise OSError(ctypes.get_errno(), "could not read macOS memory pressure")
    return info[PHYS_FOOTPRINT], level.value


def last_json(text):
    """The command prints one JSON line; skip any noise printed before it."""
    for line in reversed(text.splitlines()):
        try:
            return json.loads(line.strip())
        except ValueError:
            continue
    return None


def stop(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def main():
    argv = sys.argv[1:]
    cut = argv.index("--") if "--" in argv else len(argv)
    ap = argparse.ArgumentParser(prog="bench-memory.py", description=__doc__)
    ap.add_argument("--pid", type=int, help="monitor this process instead of the command's own")
    ap.add_argument("--sample-period", type=float, default=0.2, metavar="S",
                    help="seconds between samples (default 0.2)")
    args = ap.parse_args(argv[:cut])
    command = argv[cut + 1:]
    if not command: ap.error("no command; usage: bench-memory.py [--pid PID] [--sample-period S] -- COMMAND")
    if args.sample_period <= 0: ap.error("--sample-period must be positive")
    if sys.platform != "darwin": sys.exit("bench-memory.py: physical footprint and pressure are macOS only")

    lib = native()
    samples = []
    if args.pid is not None:
        if args.pid <= 0: ap.error("--pid must be a positive process id")
        first = sample(lib, args.pid)
        if first is None:
            ap.error(f"cannot sample pid {args.pid}; it is not running or not visible to this user")
        samples.append(first)

    start = time.perf_counter()
    interrupted = False
    target_lost = False
    with tempfile.TemporaryFile() as output:
        proc = subprocess.Popen(command, stdout=output)
        target = args.pid if args.pid is not None else proc.pid
        try:
            while proc.poll() is None:
                got = sample(lib, target)
                if got is None:
                    target_lost = args.pid is not None or proc.poll() is None
                    break
                if got[0]:
                    samples.append(got)
                time.sleep(args.sample_period)
        except KeyboardInterrupt:
            interrupted = True
        finally:
            stop(proc)
        if args.pid is not None:
            final = sample(lib, target)
            if final is None:
                target_lost = True
            else:
                samples.append(final)
        duration = time.perf_counter() - start
        output.seek(0)
        raw = output.read()
    rc = proc.returncode
    text = raw.decode("utf-8", "replace").strip()
    footprint = [words / 1e9 for words, _ in samples]
    worst = max((level for _, level in samples), default=0)
    benchmark = last_json(text) if text else None
    ok = rc == 0 and bool(samples) and not target_lost and not interrupted and benchmark is not None
    print(json.dumps({
        "ok": ok, "command": command, "target_lost": target_lost,
        "monitored": "pid" if args.pid is not None else "child", "pid": target,
        "exit_code": rc, "signal": -rc if rc is not None and rc < 0 else None,
        "duration_s": round(duration, 3), "sample_period_s": args.sample_period,
        "samples": len(samples),
        "peak_gb": round(max(footprint), 3) if footprint else None,
        "idle_gb": round(footprint[0], 3) if footprint else None,
        "end_gb": round(footprint[-1], 3) if footprint else None,
        "worst_pressure": {"level": worst, "name": PRESSURE.get(worst, f"level_{worst}")},
        "pressure_samples": Counter(PRESSURE.get(level, f"level_{level}") for _, level in samples),
        "stdout_bytes": len(raw), "benchmark": benchmark,
    }), flush=True)
    if not samples:
        print("bench-memory.py: no samples; the process was gone before the first read", file=sys.stderr)
    elif benchmark is None and text: print(text[:2000], file=sys.stderr)
    return 0 if ok else (rc if rc is not None and 0 < rc < 126 else 1)


if __name__ == "__main__":
    sys.exit(main())
