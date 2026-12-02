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
