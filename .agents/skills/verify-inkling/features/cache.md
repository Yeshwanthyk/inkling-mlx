# Prompt cache edits

Repeated and appended turns reuse the correct document. An early fact edit changes the answer.

**Behaviors.** C1 repeats the original word, C2 appends a turn, C3 edits the final question, C4 changes the opening word and C5 returns to the first document.

**User entry point.** The real streamed chat endpoint and its `usage.prompt_tokens_details.cached_tokens` field.

**Drive.** Start a fresh manual server, then run the following command from the checkout root.

```sh
.venv/bin/python llm.asm/00-engine/tests/test_inkling_cache.py > .local/verify-cache.jsonl
```

**Proof.** All six rows must pass. An identical retry must reproduce the original visible answer and total completion token count, including private reasoning. The opening edit returns BIRCH with zero reused tokens. Returning to the earlier document returns MAPLE with a positive prefix hit.

**Gotchas.** A second run on a server that already cached this fixture invalidates the cold assertion. Restart the server you own. Pass `--prefill-step N` to this check when starting a server with a different chunk than the launcher default.

## Idle unload and return to a chat

Run the installed Pi client twice against an unloaded model in one disposable server. Give the verifier at least three quiet seconds between requests to sample both sides of the release.

```sh
PYTHONPATH="$PWD/.local/qualified-runtime" .venv/bin/python .agents/skills/verify-inkling/scripts/pi_trial.py \
  --tokens 4096 --seed 11 --effort medium --window 180224 --malloc-space-efficient 1 \
  --idle-seconds 5 --out .local/verify-idle-unload.json
```

Require two observed weight releases from the same PID, correct fresh/follow-up/replay answers, real Pi cache hits on both returns, a single checkpoint write and the full output allowance. Compare the two return latencies with a fresh run of the same command with the idle flag omitted. Use each `unloaded_gb.total` for the quiet footprint. The sampler’s final value can catch a newly loaded server just after the replay.

## Two unrelated Pi chats

Send a different exact-length document to each of two Pi sessions on the same server. Return to both with a question about an ordinary named fact, then replay the first prompt. The two initial reads must miss. All three returns must hit and no additional checkpoint write should occur. The original prompt and its replay must produce the same visible answer and completion-token count.

```sh
PYTHONPATH="$PWD/.local/qualified-runtime" .venv/bin/python .agents/skills/verify-inkling/scripts/pi_switch.py \
  --tokens 65536 --seeds 31 41 --effort medium --resident-mb 16 --disk-mb 4000 \
  --out .local/verify-two-64k.json
```

Compare service footprints immediately after the first and second documents. Each sample also records host-wide file-backed pages, compressor use and swapouts. Other applications contribute to those counters. The service-level peak sums simultaneous process footprints. The resident cache limit applies to parked state. Model weights and the active request have their own allocations.

## Lossless checkpoint size

For an isolated measurement, stop the model listener you own and generate a synthetic document checkpoint. This drive uses the same native MLX prefill, chunk size and file format. It tests Zstandard levels 1 and 3 and a reversible 8 KiB bit-plane shuffle before level 3. Install the command-line codec with `brew install zstd` if needed.

```sh
LAMQ_GLOBAL_KV=q4 PYTHONPATH="$PWD/.local/qualified-runtime" .venv/bin/python \
  .agents/skills/verify-inkling/scripts/checkpoint_size.py --tokens 4096 --seed 31 \
  --out .local/verify-checkpoint-size.json
```

Use `--file PATH` in place of `--tokens N` to measure an existing synthetic safetensors file without loading a model. Every candidate must decompress to the original SHA-256. The reported times include streaming through Python, and decode time includes hashing. The bytes describe SSD capacity. Measure actual time to the next Pi answer and process footprint separately before adopting a file encoding.
