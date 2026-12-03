"""Compare raw Metal logits and decoder state across prefill kernel boundaries."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from runtime_mlx import Runtime
from runtime_mlx.inkling.generate import _prefill

from trial import ROOT, profile_identity


def tensor_digest(arrays):
    digest = hashlib.sha256()
    for array in arrays:
        host = np.ascontiguousarray(array)
        digest.update(json.dumps([host.dtype.str, host.shape]).encode() + b"\n")
        digest.update(memoryview(host).cast("B"))
    return digest.hexdigest()


def fingerprint(logits, state, tokens):
    mx.eval(logits, *state.state)
    metadata = {name: getattr(state, name) for name in
                ("seq_len", "router_mode", "kv_len", "kv_start", "kv_cap", "kv_is_sliding", "kv_k_bits", "kv_v_bits")}
    arrays = list(state.state)
    if state.l18_state is not None:
        l18 = state.l18_state
        metadata["l18"] = [l18.seen_model, l18.in_thinking, l18.prompt_h_count, l18.cached_prompt_e is not None]
        arrays.append(l18.prompt_h_sum)
        if l18.cached_prompt_e is not None:
            arrays.append(l18.cached_prompt_e)
    return dict(tokens=tokens, vocabulary=logits.shape[-1], tensors=len(arrays),
                logits=tensor_digest([logits]), tensors_sha256=tensor_digest(arrays),
                offsets_sha256=hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest())


def check_case(model, ids):
    logits, state, _, _ = _prefill(model, ids, model.make_cache(), ordered=True, prefill_chunk=64)
    return fingerprint(logits, state, len(ids))


def check_restored(model, ids, expected):
    sys.path.insert(0, str(ROOT / "llm.asm/00-engine/runtime/mlx"))
    from inkling_cache import InklingPrefixCache

    cache = InklingPrefixCache(model, 1024, storage="temporary-file")
    turns = []
    for _ in range(2):
        logits, state, _, _, reused = cache.prefill(model, ids, ordered=True, prefill_chunk=64)
        turns.append(dict(reused=reused, matches_uninterrupted=fingerprint(logits, state, len(ids)) == expected))
    return dict(turns=turns, file_bytes=cache.file_bytes, file_fallbacks=cache.file_fallbacks,
                passed=(turns[0]["reused"] == 0 and turns[1]["reused"] >= len(ids) - 97
                        and all(t["matches_uninterrupted"] for t in turns)
                        and cache.file_bytes > 0 and cache.file_fallbacks == 0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, help="compare every case to this stock-runtime report")
    parser.add_argument("--growth", action="store_true", help="also check full state after 4,097 and 8,193 input tokens")
    parser.add_argument("--restore", action="store_true",
                        help="also compare a real file checkpoint and its replay with uninterrupted 4,097-token prefill")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.restore and not args.growth:
        parser.error("--restore requires --growth")
    if args.out.exists():
        parser.error("choose a fresh output filename")
    os.environ["LAMQ_GLOBAL_KV"] = "q4"
    mx.set_cache_limit(0)
    weights = Path(os.environ.get("INKLING_WEIGHTS", ROOT / "models/inkling-5.4")).resolve()
    runtime = Runtime.load(weights)
    ids = runtime.tokenizer.encode("The archive contains a red book and a green compass. " * 32)
    # One full leading chunk covers state handoff. The tail spans all short-GEMM branches.
    tails = (1, 4, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65)
    records = [check_case(runtime.model.inner, ids[:64 + tail]) for tail in tails]
    if args.growth:
        long_ids = runtime.tokenizer.encode("The archive contains a red book and a green compass. " * 1024)
        for length in (4097, 8193):
            if len(long_ids) < length:
                raise ValueError("tokenized growth fixture is too short")
            records.append(check_case(runtime.model.inner, long_ids[:length]))
    report = dict(cases=records, mlx_active_after_cases_bytes=mx.get_active_memory(), **profile_identity(weights))
    if args.restore:
        expected = next(record for record in records if record["tokens"] == 4097)
        report["checkpoint"] = check_restored(runtime.model.inner, long_ids[:4097], expected)
    if args.baseline:
        baseline = json.loads(args.baseline.read_text())
        if baseline["model_manifest_sha256"] != report["model_manifest_sha256"]:
            parser.error("baseline uses a different weight manifest")
        report["matched"] = records == baseline["cases"]
        report["baseline_sha256"] = hashlib.sha256(args.baseline.read_bytes()).hexdigest()
    with args.out.open("x") as out:
        json.dump(report, out, indent=2)
        out.write("\n")
    print(f"{len(records)} shapes checked; {args.out}")
    return int(report.get("matched") is False or not report.get("checkpoint", {}).get("passed", True))


if __name__ == "__main__":
    raise SystemExit(main())
