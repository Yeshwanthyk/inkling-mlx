"""Measure reversible encodings of a real safetensors checkpoint, without storing prompts."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile
from time import monotonic

import numpy as np

CHUNK = 1 << 20
BLOCK = 8192


def bit_shuffle(data, reverse):
    """Transpose eight bit planes per 8 KiB block. Keep the final partial block verbatim."""
    count = len(data) // BLOCK * BLOCK
    if not count:
        return data
    values = np.frombuffer(data, dtype=np.uint8, count=count)
    shape = (-1, 8, BLOCK // 8) if reverse else (-1, BLOCK, 1)
    bits = np.unpackbits(values.reshape(shape), axis=2)
    return np.packbits(bits.swapaxes(1, 2), axis=2).tobytes() + data[count:]


def measure(source, level, shuffle):
    flags = ["zstd", "--single-thread", "-q", "-c"]
    source.seek(0)
    with tempfile.TemporaryFile() as packed:
        start = monotonic()
        with subprocess.Popen([*flags, level], stdin=subprocess.PIPE, stdout=packed) as encoder:
            with encoder.stdin as writer:
                for data in iter(lambda: source.read(CHUNK), b""):
                    writer.write(bit_shuffle(data, False) if shuffle else data)
            if encoder.wait():
                raise RuntimeError("zstd compression failed")
        encode_s = monotonic() - start
        size = packed.tell()
        packed.seek(0)
        start = monotonic()
        digest = sha256()
        with subprocess.Popen([*flags, "-d"], stdin=packed, stdout=subprocess.PIPE) as decoder:
            for data in iter(lambda: decoder.stdout.read(CHUNK), b""):
                digest.update(bit_shuffle(data, True) if shuffle else data)
            if decoder.wait():
                raise RuntimeError("zstd decompression failed")
        return dict(level=level, bit_shuffle=shuffle, compressed_bytes=size,
                    encode_s=round(encode_s, 3), decode_and_hash_s=round(monotonic() - start, 3),
                    decoded_sha256=digest.hexdigest())


def profile(source):
    source.seek(0)
    digest = sha256()
    for chunk in iter(lambda: source.read(CHUNK), b""):
        digest.update(chunk)
    size = source.tell()
    if not size:
        raise ValueError("cannot measure an empty checkpoint")
    # Numeric keys in this archive refer to the decoder template. Inventory the
    # actual tensor shapes so a different model or cache layout remains identifiable.
    source.seek(0)
    header_bytes = int.from_bytes(source.read(8), "little")
    if not 0 < header_bytes <= min(size - 8, 100_000_000):
        raise ValueError("invalid safetensors header length")
    tensors = json.loads(source.read(header_bytes))
    counts, sizes = Counter(), Counter()
    for key, tensor in tensors.items():
        if key == "__metadata__":
            continue
        shape = tensor["dtype"], tuple(tensor["shape"])
        start, end = tensor["data_offsets"]
        counts[shape] += 1
        sizes[shape] += end - start
    if sum(sizes.values()) + header_bytes + 8 != size:
        raise ValueError("tensor payloads do not account for the file size")
    inventory = [dict(dtype=dtype, shape=shape, count=counts[dtype, shape], bytes=total)
                 for (dtype, shape), total in sizes.most_common()]
    rows = []
    for level, shuffle in (("-1", False), ("-3", False), ("-3", True)):
        row = measure(source, level, shuffle)
        row["exact"] = row.pop("decoded_sha256") == digest.hexdigest()
        row["saved_percent"] = round(100 * (1 - row["compressed_bytes"] / size), 2)
        if not row["exact"]:
            raise RuntimeError("decoded archive differs from the original")
        rows.append(row)
    return dict(original_bytes=size, header_bytes=header_bytes + 8, tensor_groups=inventory,
                sha256=digest.hexdigest(), candidates=rows,
                compressor=subprocess.check_output(["zstd", "--version"], text=True, stderr=subprocess.STDOUT).strip())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--file", type=Path, help="existing synthetic safetensors checkpoint")
    source.add_argument("--tokens", type=int, help="generate an isolated Inkling fixture on the GPU")
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a fresh output file")
    if args.file is not None:
        with args.file.open("rb") as file:
            result = profile(file)
    else:
        import sys
        from trial import ROOT
        engine = ROOT / "llm.asm/00-engine"
        sys.path[:0] = [str(engine / "runtime/mlx"), str(engine / "tests")]
        from inkling_cache import FileCheckpoint, InklingPrefixCache
        from recall_fixture import make_case
        from runtime_mlx.runtime import Runtime
        import mlx.core as mx
        if not 2048 <= args.tokens <= 131072:
            parser.error("choose a document from 2,048 through 131,072 tokens")
        mx.set_cache_limit(0)
        rt = Runtime.load(ROOT / "models/inkling-5.4")
        ids, _ = make_case(rt.tokenizer, args.tokens, args.seed, "inkling")
        cache = InklingPrefixCache(rt.model.inner, 16, "temporary-file", 4000)
        cache.prefill(rt.model.inner, ids, ordered=False, prefill_chunk=64)
        saved = cache.entries[-1].state
        if not isinstance(saved, FileCheckpoint):
            raise RuntimeError("expected a private file checkpoint")
        try:
            result = profile(saved.file)
        finally:
            saved.close()
        result.update(tokens=args.tokens, seed=args.seed, source="isolated synthetic Inkling fixture")
    with args.out.open("x") as output:
        print(json.dumps(result, indent=2), file=output)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
