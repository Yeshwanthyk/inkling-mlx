---
name: verify-inkling
description: Launch the local Inkling assembly API on Apple Silicon and verify long-context recall, reasoning, cache reuse, input throughput and macOS physical footprint during RAM tuning.
---

# Verify Inkling

## Launch

From the checkout root, prepare the pinned environment, model and Lima guest using the [project README](../../../README.md). Run one model on this Mac at a time. An interactive listener and a benchmark listener each load a full checkpoint. Use a fresh filename for each run.

```sh
.venv/bin/python .agents/skills/verify-inkling/scripts/trial.py --tokens 16384 --seed 21 --effort high --step 128 --out .local/verify-16k-high.json
```

The driver starts the real NASM HTTP server and native Metal peer on an available loopback port. It checks the advertised model and completes a warm-up chat before measuring the fresh document. For a manual session, run `bin/serve` in a terminal.

## Doctor

```sh
test -f models/inkling-5.4/manifest.json
test -x llm.asm/00-engine/runtime/http-server/build/asm-llm-server-long
.venv/bin/python -c 'import mlx.core as mx, runtime_mlx; assert mx.metal.is_available()'
limactl list --format '{{.Name}} {{.Status}}' llm-asm-mlx
```

For a manual session, `curl -fsS http://127.0.0.1:18080/v1/models` must list `inkling-mini`. The trial driver performs that check against its own port. Readiness checks alone do not test generation.

## Drive

Use the [feature recipes](features/README.md) to select long-context, cache or reasoning coverage. Screen one setting at 16K, then replay the same seed at 64K. Keep weights, effort, KV type and model output budget identical across each pair. Include a second seed or an interleaved repeat before publishing a small difference. Read the latest decision in [log.md](../../../log.md) before repeating a rejected setting.

## Evidence

The standalone JSON includes the arguments, source hashes, prompt and cache token counts, final answers, prompt seconds, generated-token throughput, first-visible latency and sampled process footprint. A passing long run requires both correct answers, zero fresh cached tokens, a real follow-up hit, normal system memory pressure and at least 100 fresh input tokens/s. Inspect medium and high reasoning separately. Score general answers as well as passkeys. Keep the lower peak only when matched answers and speed survive. A handful of prompts cannot establish equivalence to the original full-precision checkpoint.

## Cleanup

The driver stops and waits for its own server PID in a finally block. Its temporary log closes after extracting request counters. Check that the JSON still exists after the process exits. For a manual session use Ctrl-C in the terminal that launched it. The shared Lima guest, weights and existing Pi registration are persistent user resources.

## Features

[Long context and footprint, cache edits, and reasoning](features/README.md).
