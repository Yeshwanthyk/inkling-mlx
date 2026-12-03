"""Sample the assembly adapter's macOS footprint before and after loading only its tokenizer."""
import json
import os
import runpy
import sys

from trial import ROOT

sys.path.insert(0, str(ROOT / "llm.asm/00-engine/runtime/mlx"))
import adapter  # Measure the import set of the actual serving process.
from mlx_lm.utils import load_tokenizer


def main():
    sampler = runpy.run_path(str(ROOT / "bin/bench-memory.py"))
    lib = sampler["native"]()
    pid = os.getpid()
    before = sampler["sample"](lib, pid)[0]
    weights = ROOT / "models/inkling-5.4"
    if adapter.model_family(weights) != "inkling":
        raise ValueError("expected the pinned Inkling model")
    tokenizer = load_tokenizer(weights)
    ids = tokenizer.encode("The earliest event was recorded in June. " * 2048, add_special_tokens=False)
    after = sampler["sample"](lib, pid)[0]
    print(json.dumps(dict(before_mb=round(before / 1e6, 1), loaded_mb=round(after / 1e6, 1), tokens=len(ids),
                          malloc_space_efficient=os.environ.get("MallocSpaceEfficient", "unset"))))


if __name__ == "__main__":
    main()
