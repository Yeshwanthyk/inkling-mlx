#!/usr/bin/env python3
"""One-shot MLX inference bench: recall correctness plus wall TTFT and decode speed.

    python bench_mlx.py --family qwen    --model qwen-0.8b      --prompt-tokens 512 --seed 0 --max-tokens 32 --prefill-step 256
    python bench_mlx.py --family inkling --model inkling-2-mini --prompt-tokens 512 --seed 0 --max-tokens 32 --prefill-step 256

Each invocation makes exactly one batch=1, greedy, uncached request. Load time and
memory are measured separately from the request. Errors propagate; nothing is swallowed.
"""
import argparse
import json
import hashlib
from array import array
import time
from pathlib import Path

import mlx.core as mx

from recall_fixture import make_case, score

# mlx_lm skips KV quantization below this many cached tokens; 0 makes --kv-bits real.
QUANTIZED_KV_START = 0


def _summarize(args, load, n_prompt, marks, text, expected, t_start, t_end, extra):
    """Turn per-token timestamps into the result record shared by both families."""
    n = len(marks)
    ttft = marks[0] - t_start if n else None
    decode_tps = (n - 1) / (marks[-1] - marks[0]) if n > 1 else None
    correct = score(text, expected)
    return {
        "ok": correct,
        "family": args.family,
        "model": str(Path(args.model).resolve()),
        "seed": args.seed,
        "correct": correct,
        "expected": list(expected),
        "reply": text,
        "prompt_tokens": n_prompt,
        "generated_tokens": n,
        "ttft_s": None if ttft is None else round(ttft, 4),
        "wall_s": round(t_end - t_start, 4),
        "decode_tokens_per_s": None if decode_tps is None else round(decode_tps, 2),
        "peak_memory_gb": round(mx.get_peak_memory() / 1e9, 3),
        "load_s": round(load["seconds"], 3),
        "load_peak_memory_gb": round(load["peak_gb"], 3),
        "load_plus_request_s": round(load["seconds"] + (t_end - t_start), 4),
        "cache": {
            "batch": 1,
            "greedy": True,
            "reused": False,
            "prefill_step": args.prefill_step,
            "kv_bits": args.kv_bits,
            "quantized_kv_start": QUANTIZED_KV_START if args.kv_bits is not None else None,
        },
        **extra,
    }


def _load_qwen(args):
    from mlx_lm import load

    t0 = time.perf_counter()
    model, tokenizer, config = load(args.model, return_config=True)
    context = config.get("text_config", config)["max_position_embeddings"]
    if args.prompt_tokens + args.max_tokens > context:
        raise ValueError(f"prompt and output budget exceed the {context}-token model window")
    return model, tokenizer, {"seconds": time.perf_counter() - t0, "peak_gb": mx.get_peak_memory() / 1e9}


def _run_qwen(args, model, tokenizer, prompt_ids, expected, load):
    from mlx_lm import stream_generate
    from mlx_lm.sample_utils import make_sampler

    kwargs = {
        "max_tokens": args.max_tokens,
        "sampler": make_sampler(temp=0.0),
        "prefill_step_size": args.prefill_step,
    }
    if args.kv_bits is not None:
        kwargs.update(kv_bits=args.kv_bits, quantized_kv_start=QUANTIZED_KV_START)

    mx.reset_peak_memory()
    parts, marks, final = [], [], None
    t_start = time.perf_counter()
    for resp in stream_generate(model, tokenizer, prompt_ids, **kwargs):
        now = time.perf_counter()
        parts.append(resp.text)
        if resp.finish_reason is None:
            marks.append(now)
        elif resp.finish_reason != "stop" and resp.generation_tokens > len(marks):
            marks.append(now)  # max_tokens hit: the final token has no pre-break yield
        final = resp
    t_end = time.perf_counter()
    if final is None:
        raise RuntimeError("mlx_lm produced no generation response")
    return _summarize(args, load, len(prompt_ids), marks, "".join(parts), expected, t_start, t_end, {})


def _load_inkling(args):
    from runtime_mlx import Runtime

    t0 = time.perf_counter()
    rt = Runtime.load(args.model)
    return rt, {"seconds": time.perf_counter() - t0, "peak_gb": mx.get_peak_memory() / 1e9}


def _run_inkling(args, rt, prompt_ids, expected, load):
    from runtime_mlx.server import OutputParser, SPECIAL

    store = getattr(getattr(rt.model, "inner", None), "split", None)
    if store is not None:
        store.reset_stats()

    mx.reset_peak_memory()
    marks, final = [], None
    t_start = time.perf_counter()
    token_ids = []
    for chunk in rt.stream_tokens(
        prompt_ids,
        max_tokens=args.max_tokens,
        temp=0.0,
        top_p=1.0,
        use_drafter=False,
        prefill_chunk=args.prefill_step,
    ):
        now = time.perf_counter()
        marks.extend([now] * len(chunk.token_ids))
        token_ids.extend(chunk.token_ids)
        final = chunk
    t_end = time.perf_counter()
    if final is None:
        raise RuntimeError("inkling produced no generation chunk")
    parser = OutputParser(rt.tokenizer, {k: rt.tokenizer.convert_tokens_to_ids(v) for k, v in SPECIAL.items()})
    visible = []
    first_content = None
    for token, timestamp in zip(token_ids, marks):
        for channel, value in parser.feed(token):
            if channel == "content" and value:
                visible.append(value)
                if first_content is None:
                    first_content = timestamp - t_start
    visible.extend(value for channel, value in parser.close() if channel == "content")
    return _summarize(
        args, load, len(prompt_ids), marks, "".join(visible), expected, t_start, t_end,
        {"finish_reason": final.finish_reason, "first_content_s": first_content,
         "split": _split_stats(rt.model)},
    )


def _split_stats(model):
    """Per-request Inkling split-expert reads and active router, or None for dense models."""
    store = getattr(getattr(model, "inner", None), "split", None)
    if store is None:
        return None
    s = store.stats
    return {
        "bytes_read": int(s["bytes_read"]),
        "read_seconds": round(float(s["read_seconds"]), 4),
        "l18_bytes_read": int(s["l18_bytes_read"]),
        "l18_seconds": round(float(s["l18_seconds"]), 4),
        "reads": int(s["reads"]),
        "router_switches": int(s["router_switches"]),
        "active_router_mode": store.active_router_mode,
        "cache_limit_bytes": int(store.cache_limit),
        "cache_peak_bytes": int(store.cache_peak_bytes),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", required=True, choices=("qwen", "inkling"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt-tokens", required=True, type=int)
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--max-tokens", required=True, type=int)
    ap.add_argument("--prefill-step", required=True, type=int)
    ap.add_argument("--kv-bits", type=int, choices=(4, 8))
    args = ap.parse_args()

    if args.prompt_tokens <= 0 or args.max_tokens <= 0 or args.prefill_step <= 0:
        ap.error("--prompt-tokens, --max-tokens and --prefill-step must be positive")
    if args.family != "qwen" and args.kv_bits is not None:
        ap.error("--kv-bits is a Qwen (mlx_lm) KV-cache option; Inkling is not supported")

    mx.random.seed(args.seed)

    if args.family == "qwen":
        model, tokenizer, load = _load_qwen(args)
        prompt_ids, expected = make_case(tokenizer, args.prompt_tokens, args.seed, args.family)
        result = _run_qwen(args, model, tokenizer, [int(t) for t in prompt_ids], expected, load)
    else:
        rt, load = _load_inkling(args)
        prompt_ids, expected = make_case(rt.tokenizer, args.prompt_tokens, args.seed, args.family)
        result = _run_inkling(args, rt, [int(t) for t in prompt_ids], expected, load)
    result["prompt_sha256"] = hashlib.sha256(array("I", prompt_ids).tobytes()).hexdigest()
    print(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
