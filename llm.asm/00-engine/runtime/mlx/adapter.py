"""MLX peer for http-server/engine_abi.inc."""
import argparse
from contextlib import closing
from copy import deepcopy
from pathlib import Path
import json
import math
import struct
import sys

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import generate_step
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.sample_utils import make_sampler
from mlx_lm.tokenizer_utils import _byte_decoder

HEADER = struct.Struct("<IIQ")
OPTIONS = struct.Struct("<If")
MAX_PROMPT_BYTES = 2 * 1024**2 + 64 * 1024
# Match MAX_GEN in the assembly server's long-context build.
MAX_GENERATED_TOKENS = 8192
BEGIN, NEXT, CANCEL = 0x1001, 0x1002, 0x1003
READY, TOKEN, END, ACK, ERROR = range(0x1101, 0x1106)


class PromptCheckpoint:
    """One optional snapshot. Recurrent layers require an exact token prefix."""

    def __init__(self, max_mb):
        self.max_bytes = max_mb * 1_000_000
        self.ids = []
        self.state = None

    def generation(self, model, ids, limit, temperature, prefill_step, kv_bits, assistant_start):
        options = dict(max_tokens=limit, sampler=make_sampler(temp=temperature),
                       prefill_step_size=prefill_step, kv_bits=kv_bits, quantized_kv_start=0)
        if not self.max_bytes:
            return generate_step(mx.array(ids), model, **options), 0

        hit = len(self.ids) if len(ids) > len(self.ids) and ids[:len(self.ids)] == self.ids else 0
        if not hit:
            self.ids, self.state = [], None
        state = deepcopy(self.state) if hit else make_prompt_cache(model)
        # Leave room for template differences when this assistant turn enters history.
        end = len(ids) - 1
        for index in range(len(ids) - 1, max(-1, len(ids) - 24), -1):
            if ids[index] == assistant_start:
                end = index
                break
        step = min(prefill_step, end - hit) if end > hit else prefill_step
        checkpoint = ((end - hit) // step) * step

        def save(processed, total):
            if processed != checkpoint or processed <= 0:
                return
            if sum(layer.nbytes for layer in state) <= self.max_bytes:
                self.ids = ids[:hit + processed]
                self.state = deepcopy(state)

        options.update(prompt_cache=state, prefill_step_size=step, prompt_progress_callback=save)
        return generate_step(mx.array(ids[hit:]), model, **options), hit


def qwen_backend(model_path, prefill_step, kv_bits, prefix_cache_mb):
    model, tokenizer, config = load(model_path, return_config=True)
    decoder = json.loads(tokenizer.backend_tokenizer.decoder.__getstate__())
    if decoder.get("type") != "ByteLevel":
        raise ValueError("This adapter requires a ByteLevel tokenizer")
    byte_values = _byte_decoder()
    added = tokenizer.get_added_vocab()
    context_limit = config.get("text_config", config)["max_position_embeddings"]
    snapshots = PromptCheckpoint(prefix_cache_mb)
    assistant_start = tokenizer.convert_tokens_to_ids("<|im_start|>")
    def begin(ids, limit, temperature):
        steps, cached = snapshots.generation(model, ids, limit, temperature, prefill_step,
                                             kv_bits, assistant_start)

        def pieces():
            with closing(steps):
                for token, _ in steps:
                    if token in tokenizer.eos_token_ids:
                        return
                    piece = tokenizer.convert_ids_to_tokens(token)
                    yield piece.encode() if piece in added else bytes(byte_values[c] for c in piece)
        return pieces(), cached

    return tokenizer, context_limit, begin


def inkling_backend(model_path, prefill_step, prefix_cache, thinking_limit, prefix_storage):
    from runtime_mlx import Runtime
    from runtime_mlx.inkling import stream_serial
    from inkling_cache import InklingPrefixCache
    from runtime_mlx.server import OutputParser, SPECIAL

    rt = Runtime.load(model_path)
    tokenizer = rt.tokenizer
    special = {k: tokenizer.convert_tokens_to_ids(v) for k, v in SPECIAL.items()}
    config = json.loads((rt.model_path / "config.json").read_text())
    window = config["text_config"]["model_max_length"]
    inner = rt.model.inner
    split = inner.split
    cache = InklingPrefixCache(inner, prefix_cache, prefix_storage) if prefix_cache else None

    def begin(ids, limit, temperature):
        # The v1 protocol reports reuse before NEXT performs the actual prefill.
        router = split.detect_router_mode(ids) if split is not None else None
        if cache is not None:
            cache.router = router
        hit = cache.match(ids) if cache is not None else None
        cached = len(hit.tokens) if hit else 0

        def pieces():
            parser = OutputParser(tokenizer, special)
            stats = {}
            mx.reset_peak_memory()
            # A caller's output budget includes hidden reasoning and answer text.
            # Leave room to close the reasoning channel and return a visible answer.
            reserve = min(64, max(4, limit // 16))
            budget = max(0, limit - reserve)
            if thinking_limit is not None:
                budget = min(budget, thinking_limit)
            steps = stream_serial(rt.model, ids, max_tokens=limit, eos_ids={special["eos"]},
                                  temp=temperature, max_thinking_tokens=budget,
                                  prefill_chunk=prefill_step, prompt_cache=cache, stats_out=stats)
            # Detect effort from the complete header even when a long system message
            # pushes its marker beyond the first prefill chunk.
            if split is not None:
                previous_router = split.router_mode_override
                split.router_mode_override = router
            try:
                with closing(steps):
                    for chunk in steps:
                        for token in chunk:
                            events = parser.feed(token)
                            if parser.done:
                                events += parser.close()
                            data = "".join(v for channel, v in events if channel == "content").encode()
                            if parser.done:
                                if data:
                                    yield data
                                return
                            # Empty pieces count grammar and reasoning tokens toward the request limit.
                            yield data
            finally:
                if split is not None:
                    split.router_mode_override = previous_router
                if stats:
                    stats["requested_output_tokens"] = limit
                    stats["retained_prefix_bytes"] = cache.nbytes if cache is not None else 0
                    if cache is not None:
                        stats.update(prefix_storage=cache.storage, retained_file_bytes=cache.file_bytes,
                                     checkpoint_bytes_written=cache.file_bytes_written, checkpoint_file_fallbacks=cache.file_fallbacks)
                    stats["retained_prefixes"] = len(cache.entries) if cache is not None else 0
                    stats["peak_mlx_gb"] = round(mx.get_peak_memory() / 1e9, 3)
                    print("Inkling " + json.dumps(stats), file=sys.stderr, flush=True)

        return pieces(), cached

    return tokenizer, window, begin


def model_family(model_path):
    manifest = Path(model_path) / "manifest.json"
    if manifest.is_file() and json.loads(manifest.read_text()).get("format", "").startswith("inkling2-packed"):
        return "inkling"
    return "qwen"


def serve(source, sink, model_path, prefill_step=512, kv_bits=None, prefix_cache_mb=0,
          inkling_prefix_cache_mb=0, max_thinking_tokens=None, inkling_prefix_storage="memory"):
    if model_family(model_path) == "inkling":
        tokenizer, context_limit, begin = inkling_backend(model_path, prefill_step, inkling_prefix_cache_mb,
                                                          max_thinking_tokens, inkling_prefix_storage)
    else:
        tokenizer, context_limit, begin = qwen_backend(model_path, prefill_step, kv_bits, prefix_cache_mb)
    generator = active = None
    try:
        while raw := source.read(HEADER.size):
            kind, size, request = HEADER.unpack(raw)
            if size > MAX_PROMPT_BYTES + OPTIONS.size:
                raise ValueError("frame exceeds the long-context build limit")
            payload = source.read(size)
            if len(payload) != size:
                raise EOFError("incomplete engine frame")
            reply, data = ERROR, b""
            try:
                if kind == BEGIN:
                    if generator is not None:
                        generator.close()
                    limit, temperature = OPTIONS.unpack_from(payload)
                    if not (1 <= limit <= MAX_GENERATED_TOKENS and math.isfinite(temperature) and 0 <= temperature <= 2):
                        raise ValueError("invalid generation settings")
                    ids = tokenizer.encode(payload[OPTIONS.size:].decode(), add_special_tokens=False)
                    if not ids or len(ids) + limit > context_limit:
                        raise ValueError("prompt outside model context window")
                    generator, cached = begin(ids, limit, temperature)
                    active = request
                    reply, data = READY, struct.pack("<II", len(ids), cached)
                elif request == active and not payload:
                    if kind == CANCEL:
                        reply = ACK
                    elif kind == NEXT:
                        piece = next(generator, None)
                        if piece is None:
                            reply = END
                        else:
                            data = piece
                            if len(data) > 4096:
                                raise ValueError("token exceeds the ABI piece limit")
                            reply = TOKEN
            except (ValueError, KeyError, struct.error, RuntimeError) as exc:
                print(f"MLX request {request}: {exc}", file=sys.stderr)
                reply, data = ERROR, b""
            if reply in (END, ACK, ERROR):
                if generator is not None:
                    generator.close()
                active = generator = None
            sink.write(HEADER.pack(reply, len(data), request) + data)
            sink.flush()
    finally:
        if generator is not None:
            generator.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    serve(sys.stdin.buffer, sys.stdout.buffer, args.model)
