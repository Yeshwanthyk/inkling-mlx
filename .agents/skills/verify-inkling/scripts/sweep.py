#!/usr/bin/env python3
"""Run matched Inkling profiles sequentially and rank them by sampled peak footprint."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from trial import CONTEXT_LENGTHS, prefix_budget_mb, profile_identity

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", nargs="+", type=int, required=True)
    ap.add_argument("--tokens", type=int, choices=CONTEXT_LENGTHS, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--effort", choices=("medium", "high"), required=True)
    ap.add_argument("--memory-mb", type=int, help="set the optional MLX scheduling guideline in decimal MB")
    ap.add_argument("--allocator-mb", type=int, default=0)
    ap.add_argument("--malloc-space-efficient", type=int, choices=(0, 1), help="macOS libmalloc policy for the server process")
    ap.add_argument("--storage", choices=("memory", "temporary-file"), default="temporary-file")
    ap.add_argument("--prefix-mb", type=int, help="checkpoint budget in decimal MB (160K: 1792, 128K: 1536, 96K: 1280, shorter: 1024)")
    ap.add_argument("--output-tokens", type=int, default=2048)
    ap.add_argument("--dir", required=True, type=Path, help="fresh or interrupted sweep directory")
    args = ap.parse_args()
    args.prefix_mb = prefix_budget_mb(args.tokens, args.prefix_mb)
    if min(args.steps) <= 0 or args.allocator_mb < 0 or args.prefix_mb <= 0 or not 1 <= args.output_tokens <= 8192:
        ap.error("invalid chunk, allocator, prefix or output budget")
    if args.memory_mb is not None and args.memory_mb <= 0:
        ap.error("--memory-mb must be positive")
    folder = args.dir.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    model = Path(os.environ.get("INKLING_WEIGHTS", ROOT / "models/inkling-5.4")).resolve()
    profile = profile_identity(model, args.malloc_space_efficient)
    paths = []
    passed = False
    identity = dict(tokens=args.tokens, seed=args.seed, effort=args.effort, output_tokens=args.output_tokens,
                    allocator_mb=args.allocator_mb, memory_mb=args.memory_mb, prefix_mb=args.prefix_mb, storage=args.storage)
    memory_suffix = "" if args.memory_mb is None else f"-m{args.memory_mb}"
    if args.malloc_space_efficient is not None:
        memory_suffix += f"-malloc{args.malloc_space_efficient}"
    for step in dict.fromkeys(args.steps):
        path = folder / f"{args.tokens}-{args.effort}-s{args.seed}-step{step}-a{args.allocator_mb}-p{args.prefix_mb}-o{args.output_tokens}-{args.storage}{memory_suffix}.json"
        if not path.exists():
            cmd = [sys.executable, str(HERE / "trial.py"), "--tokens", str(args.tokens),
                   "--seed", str(args.seed), "--effort", args.effort, "--step", str(step),
                   "--allocator-mb", str(args.allocator_mb), "--prefix-mb", str(args.prefix_mb), "--storage", args.storage,
                   "--output-tokens", str(args.output_tokens), "--out", str(path)]
            if args.memory_mb is not None:
                cmd.extend(["--memory-mb", str(args.memory_mb)])
            if args.malloc_space_efficient is not None:
                cmd.extend(["--malloc-space-efficient", str(args.malloc_space_efficient)])
            status = subprocess.run(cmd, cwd=ROOT, stdout=sys.stderr).returncode
            if not path.exists():
                return status or 1
        try:
            result = json.loads(path.read_text())
        except json.JSONDecodeError as error:
            ap.error(f"{path} contains an incomplete report ({error.msg}); keep it and use a fresh directory")
        if "error" in result:
            sys.exit(f"{path}: {result['error']}. Keep the failed report and use a fresh directory to retry.")
        if any(result.get(k) != v for k, v in dict(identity, step=step).items()):
            ap.error(f"{path} holds a different profile; use a fresh directory")
        result.setdefault("mac_malloc_space_efficient", "unset")
        if result.get("model") != model.name or any(result.get(k) != v for k, v in profile.items()):
            ap.error(f"{path} used different source or weights; choose a fresh sweep directory")
        paths.append(path)
        passed |= result["passed"]
    subprocess.run([sys.executable, str(HERE / "compare.py"), *paths], cwd=ROOT, check=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
