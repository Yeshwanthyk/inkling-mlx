# Inkling MLX

Run Inkling 2 Mini locally on Apple Silicon. The assembly server from Alexey Fateev’s `llm.asm/00-engine` handles HTTP, templates, streaming, cancellation and token accounting. LookAtMyQuant runs the model on the Mac GPU over Metal. A small Linux VM runs the x86-64 HTTP executable through Rosetta. The checkpoint stays on macOS.

## Run

On the prepared Mac, run `bin/serve` from this checkout if the service is stopped. A running instance serves `http://127.0.0.1:18080/v1/chat/completions` with model ID `inkling-mini`.

```sh
bin/serve
# In another terminal
bin/install-pi-model
pi --no-tools --no-mcp --model inkling-local/inkling-mini --thinking high
```

For Pi coding tools, stop the assembly server with Ctrl-C in its terminal, then start `bin/serve --tools` on the same port. This mode uses LookAtMyQuant’s function-call grammar and OpenAI tool response parser. Select the same model in Pi. Run `pi --model inkling-local/inkling-mini --thinking high` to use its tools. A real Pi invocation used `read` to return an unpredictable value from a local file. [Tool-call proof](results/pi-read-tool.json). The assembly endpoint accepts named reasoning levels, defaults to high and accepts up to 8,192 generated tokens with the long-context build. Pi advertises a 73,728-token total window so a 65,536-token input has room for the full output allowance. Pi’s own history compaction may run earlier. Pass `--thinking medium` in Pi for medium effort. The output budget includes private reasoning. The adapter reserves up to 64 tokens for a visible answer near exhaustion.

The launcher selects `models/inkling-5.4`. Set `INKLING_WEIGHTS="$PWD/models/inkling-2-mini"` to use the original flash-split quantization. The flash-split download is optional. Both artifacts hold the same 26.4B-parameter model architecture. Quantization affects answer quality as well as speed.

## Reproduce

Use an arm64 Python 3.12 environment, Lima, NASM and an ELF linker. Install the pinned environment with `uv venv --python 3.12 && uv pip sync requirements.lock`. Create the Lima guest and build the server following the [backend instructions](llm.asm/00-engine/runtime/mlx/README.md).

```sh
.venv/bin/hf download shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-5.4GB \
  --revision d470c9c15fdccf7380c401c7fd72e291d92c6b0d --local-dir models/inkling-5.4
# Optional comparison with the retired flash baseline
.venv/bin/hf download shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-3.9-5.6GB \
  --revision 5e4fec653bd6de51ff10bb5e1e11b4bdbe09fb45 --local-dir models/inkling-2-mini
.venv/bin/python llm.asm/00-engine/tests/bench_mlx_http.py --family inkling \
  --model models/inkling-5.4 --model-id inkling-mini --url http://127.0.0.1:18080 \
  --prompt-tokens 16384 --seed 21 --effort high --max-tokens 2048 --follow-up
.venv/bin/python llm.asm/00-engine/tests/test_inkling_cache.py
```

With the historical 16-token reasoning cap, two fresh 16K trials took 49.42 and 56.91 seconds to first visible text, down from 357.87 and 364.56 seconds. At 64K the first measured profile processed 237 input tok/s, took 278.10 s to visible text and used 8.935 GB peak MLX memory. Its 3.10 s follow-up reused 65,280 tokens. The RAM experiments target at least 100 fresh input tok/s and preserve the working checkpoint’s precision. Use the [project verifier](.agents/skills/verify-inkling/SKILL.md) for medium/high comparisons. Warm follow-ups have their own measurements. See [log.md](log.md) for the experiment history and [results](results/) for the recorded outputs.

## References and pins

- The original [00-engine](https://github.com/alesha-pro/llm.asm/tree/2a1ebaa5405aba71ff0d77da316bbf5e20a9fb82/00-engine), its [assembly HTTP server and ABI](https://github.com/alesha-pro/llm.asm/tree/2a1ebaa5405aba71ff0d77da316bbf5e20a9fb82/00-engine/runtime/http-server) and its [paged KV scheduler](https://github.com/alesha-pro/llm.asm/tree/2a1ebaa5405aba71ff0d77da316bbf5e20a9fb82/00-engine/runtime/scheduler). The Mac backend uses native MLX layer state for its checkpoints. The vendored source retains the [original MIT license](llm.asm/LICENSE).
- [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), [LookAtMyQuant runtime at 20218779](https://github.com/ShinMegamiBoson/lookatmyquant/tree/2021877957890c2e7059b8a524a8b3b3d74d0821), [flash-split weights at 5e4fec65](https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-3.9-5.6GB/tree/5e4fec653bd6de51ff10bb5e1e11b4bdbe09fb45), [5.4 GB weights at d470c9c1](https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-5.4GB/tree/d470c9c15fdccf7380c401c7fd72e291d92c6b0d) and the [original post](https://x.com/shinboson/status/2127440824640409865).
- [Apple MLX](https://github.com/ml-explore/mlx), [MLX-LM](https://github.com/ml-explore/mlx-lm), [Lima’s Rosetta support](https://lima-vm.io/docs/config/multi-arch/) and [Pi](https://pi.dev/).
- [MLX allocator measurements](https://github.com/ml-explore/mlx/blob/main/mlx/memory.h), [Inkling chunked prefill and prompt cache](https://github.com/ShinMegamiBoson/lookatmyquant/blob/2021877957890c2e7059b8a524a8b3b3d74d0821/runtime_mlx/inkling/generate.py), and [native-weight Metal attention research](https://github.com/Quorafind/inkling2-mlx).
- Apple MLX documents [KV cache updates](https://ml-explore.github.io/mlx/build/html/usage/kv_cache.html) and [file-backed tensor serialization](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.save_safetensors.html). The pinned runtime also implements [prompt-cache storage](https://github.com/ShinMegamiBoson/lookatmyquant/blob/2021877957890c2e7059b8a524a8b3b3d74d0821/runtime_mlx/prompt_cache_disk.py).
- [Inference optimisation skill, pinned](https://github.com/sybil-solutions/inference-optimisation-skill/tree/fda968e7fc1996aa23c67139c755fe541c9d4be0/skills/inference-optimisation).
- Earlier proxy runs used [Qwen 0.8B](https://huggingface.co/mlx-community/Qwen3.5-0.8B-4bit/tree/da28692b5f139cb0ec58a356b437486b7dac7462) and [Qwen 4B](https://huggingface.co/mlx-community/Qwen3.5-4B-4bit/tree/0e7ffd5c629ef7719d4cbc04069232580bfa9d9c). External Qwen comparisons on another 24 GB M4 Pro included [8K](https://omlx.ai/benchmarks/performance/839jskq0), [16K](https://omlx.ai/benchmarks/performance/yi08o4yr), [32K](https://omlx.ai/benchmarks/performance/uqjfqijq) and [64K](https://omlx.ai/benchmarks/performance/0thu77xv).
