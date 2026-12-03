"""Measure two unrelated Inkling documents and return to each through real Pi sessions."""
import argparse
from contextlib import ExitStack
import json
import math
import re
from pathlib import Path
import subprocess
import tempfile

from pi_context import MARKER, archive_document, ask, configure_trial_agent
from trial import CONTEXT_LENGTHS, PY, ROOT, finish_service_sample, profile_identity, server
from bench_mlx_http import middle_fact
from recall_fixture import load_tokenizer, score


def sample_after_turn(pid, directory, name):
    dest = directory / f"{name}-footprint.json"
    subprocess.run([PY, Path(__file__).with_name("service_memory.py"), "--pid", str(pid), "--out", dest],
                   check=True, stdout=subprocess.DEVNULL)
    vm = subprocess.check_output(["vm_stat"], text=True)
    page_size = int(re.search(r"page size of (\d+) bytes", vm)[1])
    pages = {key: int(value) for key, value in re.findall(r"^([^:\n]+):\s+(\d+)\.", vm, re.MULTILINE)}
    return dict(service_gb=json.loads(dest.read_text())["last_gb"], mac_vm=dict(
        page_size=page_size, file_backed_bytes=pages["File-backed pages"] * page_size,
        compressed_bytes=pages["Pages occupied by compressor"] * page_size,
        swapouts_pages=pages["Swapouts"]))


def conversations(args, log, directory, pid):
    tok = load_tokenizer(ROOT / "models/inkling-5.4")
    marker = ask(args, MARKER)["prompt_tokens"]
    docs = []
    turns = []
    for seed in args.seeds:
        text, keys, _ = archive_document(tok, args.tokens, seed, marker)
        question, name = middle_fact(text)
        session = directory / f"chat-{seed}.jsonl"
        docs.append((session, question, name))
        row = ask(args, text, session)
        turns.append(dict(row, seed=seed, kind="fresh", expected=keys, correct=score(row["reply"], keys),
                          after=sample_after_turn(pid, directory, f"fresh-{seed}")))
    for seed, (session, question, name) in zip(args.seeds, docs, strict=True):
        row = ask(args, question, session)
        turns.append(dict(row, seed=seed, kind="resume", expected=name,
                          correct=row["reply"].strip(" .\t\n").casefold() == name.casefold(),
                          after=sample_after_turn(pid, directory, f"resume-{seed}")))
    # Replay the original document to compare both the answer and generated token count.
    text, keys, _ = archive_document(tok, args.tokens, args.seeds[0], marker)
    row = ask(args, text)
    turns.append(dict(row, seed=args.seeds[0], kind="replay", expected=keys, correct=score(row["reply"], keys)))
    counters = [json.loads(line[8:]) for line in log.read_text().splitlines() if line.startswith("Inkling {")]
    # The server warm-up and Pi calibration precede the five requests above.
    if len(counters) != 2 + len(turns):
        raise ValueError(f"expected seven isolated request counters, found {len(counters)}")
    for turn, stats in zip(turns, counters[2:], strict=True):
        for client_key, server_key in (("prompt_tokens", "prompt_tokens"), ("cached_tokens", "prompt_cached_tokens")):
            if turn[client_key] != stats[server_key]:
                raise ValueError(f"Pi and server disagree about {client_key}")
        turn["server"] = {k: v for k, v in stats.items()
                          if k.startswith(("retained_", "checkpoint_")) or k in
                          ("requested_output_tokens", "prompt_s", "decode_tok_s", "peak_mlx_gb", "thinking_tokens")}
    return turns


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tokens", type=int, choices=CONTEXT_LENGTHS, required=True)
    ap.add_argument("--seeds", type=int, nargs=2, required=True)
    ap.add_argument("--effort", choices=("medium", "high"), required=True)
    ap.add_argument("--window", type=int, default=180224)
    ap.add_argument("--resident-mb", type=int, required=True)
    ap.add_argument("--disk-mb", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.seeds[0] == args.seeds[1] or min(args.resident_mb, args.disk_mb) <= 0 or args.window < args.tokens + 8192:
        ap.error("use distinct seeds, positive quotas, and an estimate window with output headroom")
    if args.out.exists():
        ap.error("choose a fresh output filename")
    report = dict(passed=False, tokens=args.tokens, seeds=args.seeds, effort=args.effort, window=args.window,
                  resident_mb=args.resident_mb, disk_mb=args.disk_mb,
                  **profile_identity(ROOT / "models/inkling-5.4", 1))
    try:
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as cleanup:
            folder = Path(tmp)
            log = folder / "server.log"
            with log.open("w") as out, server(64, args.resident_mb, 0, out, 0, "temporary-file",
                                              malloc_space_efficient=1, disk_mb=args.disk_mb) as (pid, url):
                stats = folder / "service.json"
                meter = subprocess.Popen([PY, Path(__file__).with_name("service_memory.py"), "--watch", "--pid",
                                          str(pid), "--out", stats], stdout=subprocess.DEVNULL)
                cleanup.callback(finish_service_sample, meter, stats, report)
                args.agent_dir = folder
                configure_trial_agent(folder, url, args.window)
                rows = report["turns"] = conversations(args, log, folder, pid)
        fresh, resumed = rows[:2], rows[2:]
        writes = [row["server"]["checkpoint_bytes_written"] for row in rows]
        one_write_each = writes[1] > writes[0] and len(set(writes[1:])) == 1
        both_on_disk = all(0 < row["server"]["retained_file_bytes"] == written for row, written in zip(rows, writes, strict=True))
        durations = [row["server"]["prompt_s"] for row in fresh]
        if not all(math.isfinite(seconds) and seconds > 0 for seconds in durations):
            raise ValueError("missing or invalid fresh server prefill duration")
        rates = report["fresh_input_tok_s"] = [row["prompt_tokens"] / seconds
                                               for row, seconds in zip(fresh, durations, strict=True)]
        ram_limit = args.resident_mb * 1_000_000
        disk_limit = args.disk_mb * 1_000_000
        stats = [row["server"] for row in rows]
        checks = report["checks"] = {
            "correct_answers": all(row["correct"] for row in rows),
            "full_output_budget": all(s["requested_output_tokens"] == 8192 for s in stats),
            "cold_inputs": all(row["prompt_tokens"] == args.tokens and row["cached_tokens"] == 0 for row in fresh),
            "warm_returns": all(row["cached_tokens"] >= args.tokens - 97 for row in resumed),
            "exact_replay": (rows[-1]["reply"], rows[-1]["generated_tokens"]) == (rows[0]["reply"], rows[0]["generated_tokens"]),
            "two_files": both_on_disk and rows[1]["server"]["retained_prefixes"] >= 2,
            "no_extra_writes": one_write_each,
            "healthy_storage": all(s["checkpoint_file_fallbacks"] == s["checkpoint_file_failures"]
                                   == s["checkpoint_restore_failures"] == 0 for s in stats),
            "bounded_storage": all(s["retained_prefix_limit_bytes"] == ram_limit and s["retained_file_limit_bytes"] == disk_limit
                                   and s["retained_resident_bytes"] <= ram_limit and s["retained_file_bytes"] <= disk_limit for s in stats),
        }
        report["functional_passed"] = all(checks.values())
        report["passed"] = report["functional_passed"] and min(rates) >= 100 and report["service_memory"]["worst_pressure_level"] == 1
    except (ValueError, KeyError, OSError, RuntimeError, subprocess.SubprocessError) as error:
        report["error"] = str(error)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as out:
        print(json.dumps(report, indent=2), file=out)
    print(json.dumps({k: v for k, v in report.items() if k in ("passed", "functional_passed", "fresh_input_tok_s", "service_memory", "error")}))
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
