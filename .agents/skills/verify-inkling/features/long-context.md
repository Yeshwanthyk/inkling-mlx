# Long context and RAM

A fresh document yields three correct passkeys. A follow-up retrieves a name from the middle.

**Behaviors.** LC1 scores values near 10%, 50% and 90% of the full input. LC2 checks the actual cached token count on a different question. LC3 records peak Mac process footprint while both requests execute.

**User entry point.** Streamed requests to `/v1/chat/completions` on the assembly API.

**Drive.** Run the 16K example in [Launch](../SKILL.md), then run the identical command with `--tokens 65536` and a fresh output path. Change one of `--step`, `--prefix-mb` or `--allocator-mb` per experiment. Record the weight revision and effort.

**Proof.** The JSON must have `passed: true`. Compare `memory.peak_gb` across the same workload, plus `response.ttft_s`, `fresh_input_tok_s` and each runtime row. One decimal GB equals one billion bytes.

**Gotchas.** Prompt-cache reuse invalidates a fresh-input speed claim. Samples at 0.2 s can miss shorter spikes. MLX active peak, process footprint and system-wide RAM have different scopes. High reasoning can extend the wait for visible text after prefill finishes.
