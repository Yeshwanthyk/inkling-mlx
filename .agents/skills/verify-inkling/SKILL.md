---
name: verify-inkling
description: Drive the native Inkling Pi server and the assembly reference on Apple Silicon and verify long-context recall, reasoning, cache reuse, input throughput and macOS physical footprint during RAM tuning.
---

# Verify Inkling

## Launch

For Pi, follow the [project README](../../../README.md) and launch `bin/serve`. Confirm `/health` is idle before reserving the GPU for a long test. The [same-session native Pi check](features/reasoning.md#native-pi-document-and-tools) covers a document, an actual tool call and a cached follow-up.

For the assembly performance baseline, also prepare the Lima guest. Run one model on this Mac at a time. An interactive listener and a benchmark listener each load a full checkpoint. Use a fresh filename for each run.

```sh
.venv/bin/python .agents/skills/verify-inkling/scripts/trial.py --tokens 16384 --seed 21 --effort high --step 64 --service-memory --out .local/verify-16k-high.json
```

To measure the qualified low-RAM profile, prefix the driver command with `PYTHONPATH="$PWD/.local/qualified-runtime"`. It records the active source hashes. Run `bin/serve --low-ram` for a manual session on the same profile.

The driver starts the real NASM HTTP server and native Metal peer on an available loopback port. It checks the advertised model and completes a warm-up chat before measuring the fresh document. For a manual assembly session, run `bin/serve --low-ram` in a terminal. A valid `serve.py` invocation starts a foreground server. Use `serve.py --help` to inspect flags and the isolated trial driver to test startup during a dedicated GPU window.

## Doctor

For native Pi, check the model ID and queue at `/v1/models` and `/health`. The assembly reference additionally requires the built executable and guest below.

```sh
test -f models/inkling-5.4/manifest.json
test -x llm.asm/00-engine/runtime/http-server/build/asm-llm-server-long
.venv/bin/python -c 'import mlx.core as mx, runtime_mlx; assert mx.metal.is_available()'
limactl list --format '{{.Name}} {{.Status}}' llm-asm-mlx
```

After a weight download or a model change, run `.venv/bin/hf cache verify shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-5.4GB --revision d470c9c15fdccf7380c401c7fd72e291d92c6b0d --local-dir models/inkling-5.4` before timing. This reads the weights and belongs outside the performance run.

For a manual session, `curl -fsS http://127.0.0.1:18080/v1/models` must list `inkling-mini`. The trial driver performs that check against its own port. Readiness checks alone do not test generation.

## Drive

Use the [feature recipes](features/README.md) to select long-context, cache or reasoning coverage. Screen one setting at 16K, then replay the same seed at 64K. Keep weights, effort, KV type and model output budget identical across each pair. Include a second seed or an interleaved repeat before publishing a small difference. Use `python3 .agents/skills/verify-inkling/scripts/compare.py results/anchor*-high-16384-s21.json` to rank matching reports by measured peak and identify failed gates. It rejects mixed model, precision, effort, length, seed and output budgets. Read the latest decision in [log.md](../../../log.md) before repeating a rejected setting.

To sweep several chunk sizes on one GPU, run:

```sh
.venv/bin/python .agents/skills/verify-inkling/scripts/sweep.py \
  --tokens 16384 --effort high --seed 21 --steps 256 128 64 32 --dir .local/sweep-16k
```

The command starts one server at a time, retains successful and failed measurements, and ranks matching runs. Repeating the same command resumes completed profiles. Use a fresh directory after changing weights or serving code. An incomplete report or a launch error remains available for diagnosis. The TSV goes to stdout and trial progress goes to stderr. Promote the best passing setting to 65,536 tokens, then exercise a second seed and the other effort. Both drivers select checkpoint budgets of 1,280 MB at 98,304 tokens, 1,536 MB at 131,072 and 1,792 MB at 163,840. Shorter trials use 1,024 MB. Set `--prefix-mb` for a matched budget comparison.

## Evidence

For the 64K release check, use `--tokens 65536 --step 64 --allocator-mb 0 --storage temporary-file --service-memory`. Add `--retry-output-tokens 8192` to exercise Pi’s full output allowance on the same document after its follow-up. The service sampler includes the VM, Lima, and SSH, and records their simultaneous peak with the model.

For long Pi chats, run the CPU [request budget check](features/reasoning.md) before a full GPU pass. The isolated `pi_trial.py` drive collects Pi quality, cache behavior, model footprint and whole-service peak in the same pass. On the live pass, give `pi_context.py` the server log to check that Pi requested the full output allowance on the fresh document, follow-up and replay.

The standalone JSON includes the arguments, source hashes, prompt and cache token counts, final answers, prompt seconds, generated-token throughput, first-visible latency and sampled process footprint. A passing long run requires both correct answers, zero fresh cached tokens, a real follow-up hit, normal system memory pressure and at least 100 fresh input tokens/s. Inspect medium and high reasoning separately. Score general answers as well as passkeys. Keep the lower peak only when matched answers and speed survive. A handful of prompts cannot establish equivalence to the original full-precision checkpoint.

## Cleanup

The driver stops and waits for its own server PID in a finally block. Its temporary log closes after extracting request counters. Check that the JSON still exists after the process exits. For a manual session use Ctrl-C in the terminal that launched it. The shared Lima guest, weights and existing Pi registration are persistent user resources.

## Features

[Assembly HTTP, long context and footprint, cache edits, and reasoning](features/README.md).
