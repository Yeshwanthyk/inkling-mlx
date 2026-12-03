# Long context and RAM

A fresh document yields three correct passkeys. A follow-up retrieves a name from the middle.

**Behaviors.** LC1 scores values near 10%, 50% and 90% of the full input. LC2 checks the actual cached token count on a different question. LC3 records peak Mac process footprint while both requests execute.

**User entry point.** Streamed requests to `/v1/chat/completions` on the assembly API.

**Drive.** Run the 16K example in [Launch](../SKILL.md), then run the identical command with `--tokens 65536` and a fresh output path. Change one of `--step`, `--storage memory|temporary-file`, `--prefix-mb` or `--allocator-mb` per experiment. Check `checkpoint_file_fallbacks`, actual scratch bytes and the before/after footprint for storage experiments. Record the weight revision and effort. Add `--retry-output-tokens 8192` to replay the original document after its follow-up. The retry must still hit the cache, retrieve the passkeys, and stay within normal memory pressure with the full Pi output allowance. Its time and footprint are reported separately.

**Proof.** The JSON must have `passed: true`. Compare `memory.peak_gb` across the same workload, plus `response.ttft_s`, `fresh_input_tok_s` and each runtime row. One decimal GB equals one billion bytes.

**Gotchas.** Prompt-cache reuse invalidates a fresh-input speed claim. Samples at 0.2 s can miss shorter spikes. MLX active peak, process footprint and system-wide RAM have different scopes. High reasoning can extend the wait for visible text after prefill finishes.

Use `trial.py --service-memory` to sample the assembly service through a complete trial. For a separately launched server, run the following command. Use its native launcher PID. Omit `--watch` for a single sample, or leave it set to record the largest simultaneous total until that server exits.

```sh
.venv/bin/python .agents/skills/verify-inkling/scripts/service_memory.py \
  --pid "$(cat .local/server.pid)" --watch --out .local/verify-service-memory.json
```

The sampler verifies the launcher path, finds the Rosetta VM process by its open Lima disk and follows the launcher's SSH child. It sums their macOS physical footprints and the Lima host agent’s in the same sample. The OS, benchmark client and Pi remain outside this service total.

For a kernel or lifetime change, capture the stock runtime with
`.venv/bin/python .agents/skills/verify-inkling/scripts/parity.py --out .local/stock-parity.json`.
Run it again on the candidate with `--baseline .local/stock-parity.json --out .local/candidate-parity.json`.
Each case starts with a full 64-token chunk. The trailing 1–65 tokens exercise projection dispatch boundaries. The verifier compares every final-token vocabulary logit, the KV and convolution tensors and their offsets, and L18 state if the checkpoint has it. Run this on the same Mac and MLX version. Pair it with the real HTTP trial to check cache restoration and generated answers.

To probe 98,304 fresh tokens, use `--tokens 98304 --prefix-mb 1280 --step 64 --service-memory`.
The extra budget allows the file-backed checkpoint to grow past the 64K profile’s 1,024 MB. Check the reported file bytes and the hit on the different follow-up question. Pi’s configured window is a separate limit.

To reproduce the projection and prior-chunk lifetime experiment, copy the locked runtime into a disposable directory. Apply the tracked diff there, then pass that directory on the child process's module path. The installed wheel stays available as the stock control.

```sh
root="$PWD"
variant=$(mktemp -d)
package=$(.venv/bin/python -c 'import importlib.util as u; from pathlib import Path; print(Path(u.find_spec("runtime_mlx").origin).parent)')
cp -R "$package" "$variant/runtime_mlx"
(cd "$variant" && patch -p1 < "$root/results/r2-prefill-experiment.patch")
PYTHONPATH="$variant" .venv/bin/python .agents/skills/verify-inkling/scripts/parity.py \
  --baseline .local/stock-parity.json --out .local/candidate-parity.json
PYTHONPATH="$variant" .venv/bin/python .agents/skills/verify-inkling/scripts/trial.py \
  --tokens 65536 --effort medium --seed 31 --step 64 --service-memory --out .local/candidate-64k.json
```

The trial and sweep record the installed model, prefill, batch and kernel source hashes, in addition to the model manifest and assembly adapter. Use a new output directory when any of these change.

Use `trial.py --memory-mb 6200` or `sweep.py --memory-mb 6200` to test the public MLX scheduler guideline on the assembly path. Its launcher equivalent is `bin/serve --low-ram --mlx-memory-mb 6200`. Omitting the option uses MLX's device default. The guideline controls when MLX waits for outstanding work. The process and VM have their own measured footprints, and one request can exceed the scheduler guideline. Keep the reusable allocator setting, output budget and weights fixed for a paired measurement.


The recipe above reproduces the earlier two-change prefill benchmark. For the current long-context Pi profile use `bin/serve --low-ram` and the [qualified runtime recipe](../../../../README.md#low-ram-runtime). Its 1,536 MB checkpoint budget fits the 128K document. The [Pi verifier](reasoning.md) exercises a fresh conversation and a different follow-up in the same session.

For the 131,072-token trial, use `--tokens 131072 --prefix-mb 1536 --step 64 --service-memory --retry-output-tokens 8192`. The harness verifies that the public API and decoder agree on the number of cached tokens. Both the new question and the replay must reuse the original document up to one prefill chunk and its editable tail. A hit on the chat template alone fails this check.

For changes to cache capacity, add `--growth` to **both** parity captures. This also compares final-token logits, full physical state and logical offsets after 4,097 and 8,193 tokens, crossing the 256-token allocation boundary. Use the same prompt lengths on both sides; retain the short kernel-boundary cases. Include a real fresh/follow-up HTTP trial at 64K before choosing a growth policy.

For snapshot changes, add `--growth --restore` to the candidate parity run. It checks that an uninterrupted prefill, the first checkpointed prefill and a restored replay all produce the same final logits, decoder tensors and offsets at 4,097 tokens. Inspect both the hit and file-fallback counts. A state digest on the uninterrupted path alone does not exercise serialization.

When two changes save memory in different phases, compare the original, each change by itself, then both on the same document. Record the allocator peak before and after the checkpoint write alongside sampled Mac footprint. At 64K the checkpoint clone masked the GPU scheduling change. The combined measurement determined whether both belonged in the long-context profile.
