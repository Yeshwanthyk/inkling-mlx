# macOS MLX backend

The original NASM server in `../http-server` handles the OpenAI-compatible HTTP API, Inkling and Qwen chat formatting, streaming, token usage, stop strings, cancellation and the request queue. Its Linux x86-64 executable runs under Rosetta in a small Lima guest. The resident MLX backend runs on the macOS host and uses Metal on the Apple GPU. A private SSH channel carries the existing 16-byte engine frames. Model weights stay on the host. The launcher recognizes packed Inkling models from their manifest. The host uses LookAtMyQuant for Inkling and MLX-LM for Qwen.

## Run in the prepared workspace

Run these commands from the directory containing `llm.asm`, `.venv` and `models/`. The guest name is `llm-asm-mlx`. The launcher starts this guest if it is stopped.

```sh
LAMQ_SPLIT_CACHE_MB=256 LAMQ_GLOBAL_KV=q4 .venv/bin/python llm.asm/00-engine/runtime/mlx/serve.py \
  --model models/inkling-5.4 --model-id inkling-mini --port 8080 --prefill-step 64 --mlx-cache-mb 0 \
  --inkling-prefix-cache --inkling-prefix-storage temporary-file
```

```sh
curl -sN http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"inkling-mini","messages":[{"role":"user","content":"What is the capital of Japan?"}],"temperature":0,"max_tokens":64,"stream":true}'
```

Use the configured model ID in each request. For the standard Qwen path, use `--model ./qwen-4b --port 8080` as the launcher arguments. The listener binds to loopback. Ctrl-C releases the model, port and guest relay. The VM can then be stopped with `limactl stop llm-asm-mlx`.

## Build on another Apple Silicon Mac

Dependencies are an arm64 Python 3.12 environment with `mlx-lm==0.32.2`, `mlx==0.32.5` and `mlx-metal==0.32.5`, plus Lima, NASM and the ELF linker `ld.lld`. The tokenizer benchmarks used Transformers 5.25.1. Set `ELF_LD` to the installed ELF linker's path if it is outside the shell PATH. Run from the repository root.

```sh
uv venv --python 3.12
uv pip sync requirements.lock
.venv/bin/hf download shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-5.4GB \
  --revision d470c9c15fdccf7380c401c7fd72e291d92c6b0d --local-dir models/inkling-5.4
# Optional Qwen checkpoint
.venv/bin/hf download mlx-community/Qwen3.5-4B-4bit \
  --revision 0e7ffd5c629ef7719d4cbc04069232580bfa9d9c --local-dir qwen-4b
make -C llm.asm/00-engine/runtime/http-server LD="${ELF_LD:-ld.lld}" build/asm-llm-server-long
limactl start --name=llm-asm-mlx --vm-type=vz --rosetta --memory=0.375 --cpus=2 \
  --disk=4 --mount-none --tty=false \
  --set '.containerd.system=false | .containerd.user=false' template:alpine
limactl shell --workdir /tmp llm-asm-mlx sudo apk add socat
```

The 384 MiB guest passed the standard and long server suites on the M4 Pro. NASM reserves large HTTP buffers with anonymous mappings so unused client slots stay off the resident set. Give the guest more memory for workloads that keep many large request bodies in flight.

The long-context build accepts a 2 MiB HTTP body and a rendered prompt up to 2 MiB plus 64 KiB. A queued request or an active prefill has a 30-minute timeout. The original `make all` build retains its upstream limits. The model window includes both input and reserved output, and the long-context HTTP server accepts up to 8,192 new tokens. A token budget and a byte budget constrain the request independently.

## Memory and repeated requests

`--prefill-step 512` sets the number of prompt tokens evaluated per chunk. Smaller chunks can reduce peak allocations. `--kv-bits 4` and `--kv-bits 8` select Qwen's quantized attention cache from token zero. New Qwen requests use the native cache precision by default.

`--prefix-cache-mb 512` enables one reusable checkpoint with a 512 MB budget for its MLX layer state. The default is zero to release the completed request's state. A hit requires an exact token prefix. The checkpoint includes both attention and recurrent layers, and the server reports the actual skipped tokens in `usage.prompt_tokens_details.cached_tokens`. A changed prefix starts fresh. The budget applies to the retained checkpoint. Active request memory, token IDs, weights and the VM use additional memory.

For Inkling, `--inkling-prefix-cache` gives the process 1,024 decimal MB for exact checkpoints. Use `--inkling-prefix-cache-mb N` to change the budget. The assembly launcher uses 1,280 MB with `bin/serve --assembly` and 1,536 MB with `bin/serve --low-ram`. The default native Pi launcher uses the same checkpoint implementation with separate budgets of 16 MB of resident payload and 4 GB of files. These are logical retention budgets allocated on demand. Long prompts keep one checkpoint near the end on a prefill chunk boundary. Short follow-ups reuse it until the checkpoint can advance by at least 512 tokens. An edit before the retained prefix requires a fresh prefill. The server reports the exact number of tokens it skipped. The cache is process-local and optional. With `--inkling-prefix-storage temporary-file`, snapshots of at least 1,024 tokens write native tensor bytes directly from the paused serial decoder into an unlinked temporary file. Tensor shapes, dtypes, router, convolution and L18 state survive a restore. Eviction and process exit release the files. Short snapshots stay in RAM. The byte budget counts logical state, including token IDs. The log reports file bytes, total writes and any fallback to RAM. Pass `--inkling-prefix-storage memory` for RAM-only checkpoints. `LAMQ_GLOBAL_KV=q4` selects LookAtMyQuant’s 4-bit global attention cache. `LAMQ_SPLIT_CACHE_MB` caps the separate on-demand expert store in the flash-split checkpoint. `--mlx-cache-mb` sets the decimal MB of reusable allocation buffers across MLX operations. Each setting controls a different source of memory use.

For an independent SSD budget, pass `--inkling-prefix-disk-mb N` with temporary-file storage and a positive resident cache budget. In that mode the server skips a checkpoint on a failed write. It reports logical bytes, retained RAM payloads and file bytes separately. Both quotas apply to retained entries. The 64K two-document GPU measurement is pending. [Configuration and verification](../../../../README.md#keep-several-long-documents-on-ssd-experimental).

The assembly renderer supports plain system, user and assistant messages with string content and assistant reasoning history. It accepts the named `reasoning_effort` levels in the pinned template and defaults to high. `--max-thinking-tokens 16` caps internal reasoning for latency-sensitive requests. With the default, reasoning can use the requested output budget apart from a small reserve of at most 64 tokens for the visible answer. The SSE stream carries visible answer text. Completion usage includes generated grammar and reasoning tokens. The host log records prompt time, generated-token throughput and peak MLX allocations without logging chat content.

## Reproduce a measurement

```sh
.venv/bin/python llm.asm/00-engine/tests/bench_mlx_http.py --family inkling --model models/inkling-5.4 --model-id inkling-mini \
  --url http://127.0.0.1:8080 --prompt-tokens 16384 --seed 21 --effort high --max-tokens 2048 --follow-up
/usr/bin/time -l .venv/bin/python llm.asm/00-engine/tests/bench_mlx.py \
  --family qwen --model ./qwen-4b --prompt-tokens 65536 --seed 11 \
  --prefill-step 512 --max-tokens 96
```

The HTTP benchmark checks the server's input token count and scores the final streamed text. Each synthetic record has three independently seeded passkeys near 10%, 50% and 90% of the prompt. A strict pass requires exactly those three six-digit values in order. Repeating a value in an explanation also fails the strict score. The direct benchmark reports wall time to the first model token, subsequent tokens/s, and peak active MLX allocations. macOS `time -l` reports the process's peak footprint separately. Neither includes the HTTP VM. Run one inference workload at a time.

## Direct Inkling comparison

To compare the assembly endpoint with native LookAtMyQuant, use the same local weights. The split checkpoint occupies 9.46 GB on disk.

```sh
.venv/bin/lamq serve models/inkling-5.4 --device mlx --host 127.0.0.1 --port 8081 --max-batch 1
LAMQ_SPLIT_CACHE_MB=256 .venv/bin/python llm.asm/00-engine/tests/bench_mlx.py \
  --family inkling --model models/inkling-2-mini --prompt-tokens 512 --seed 11 \
  --prefill-step 256 --max-tokens 128
```

The benchmark counts generated thinking tokens for decode throughput. It scores the final visible answer through the runtime's output parser and reports time to first visible content separately. Split-store counters measure bytes submitted to reads and can include filesystem-cache hits. The Mac measurements used [LookAtMyQuant at 2021877](https://github.com/ShinMegamiBoson/lookatmyquant/tree/2021877957890c2e7059b8a524a8b3b3d74d0821) and [the pinned Inkling weights](https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-3.9-5.6GB/tree/5e4fec653bd6de51ff10bb5e1e11b4bdbe09fb45).

On the assembly path, `--mlx-memory-mb N` supplies a positive decimal-MB guideline to `mx.set_memory_limit`. The scheduler can wait for outstanding GPU work when allocations exceed that level. Leave it unset for the MLX device default. Use the [project verifier](../../../../.agents/skills/verify-inkling/SKILL.md) to measure peak physical footprint and speed on the desired context length. [MLX scheduler](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/scheduler.cpp).
