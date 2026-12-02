# Inkling MLX

Run Inkling 2 Mini locally on Apple Silicon. The assembly server from Alexey Fateev’s `llm.asm/00-engine` handles HTTP, templates, streaming, cancellation and token accounting. LookAtMyQuant runs the model on the Mac GPU over Metal. A small Linux VM runs the x86-64 HTTP executable through Rosetta. The checkpoint stays on macOS.

The assembly HTTP profile with 96K checkpoint capacity is pinned at [m4-pro-96k-http-v2](https://github.com/Yeshwanthyk/inkling-mlx/tree/m4-pro-96k-http-v2). The prepared listener uses the locked upstream MLX runtime. The lower-peak runtime is available as an opt-in copy. The original 64K configuration is pinned at [m4-pro-64k-ram-v1](https://github.com/Yeshwanthyk/inkling-mlx/tree/m4-pro-64k-ram-v1). The prepared Mac runs the assembly service in the `inkling-local` tmux session. Attach with `tmux attach -t inkling-local` to see or stop it.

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

The assembly launcher allows 1,280 decimal MB of exact retained state. A single 98,304-token document at medium reasoning used a 1.120 GB temporary checkpoint; the follow-up reused 98,240 tokens. The stock runtime read 158.0 fresh tokens/s with a 9.296 GB whole-service peak. The first answer took 637.7 s and the different follow-up took 7.3 s. For the previous cache budget pass `--inkling-prefix-cache-mb 1024`. Pi still has its verified 73,728-token total window. Use the assembly HTTP API for the 96K input profile. [96K stock run and full-budget replay](results/r2-stock-medium-98304-s31.json).

## M4 Pro performance

These batch-one runs used the 24 GiB M4 Pro, 64-token prefill chunks, an MLX allocator cache of zero, the 384 MiB assembly guest and one exact file-backed checkpoint. Each document starts with zero cached tokens. The follow-up asks a different question about the same document. The output allowance for the table is 2,048 tokens.

| Fresh input / effort | Input tok/s | Generated tok/s | First visible | Follow-up visible | Peak model process | Peak whole service |
|---|---:|---:|---:|---:|---:|---:|
| [16K / high](results/direct-control-high-16384-s21.json) | 209.0 | 24.5 | 95.3 s | 4.8 s | 7.41 GB | 7.93 GB |
| [64K / medium](results/pinned-medium-65536-s31.json) | 175.8 | 20.5 | 385.9 s | 6.0 s | 8.22 GB | 8.67 GB |
| [64K / high](results/pinned-high-65536-s41.json) | 176.1 | 20.5 | 468.4 s | 8.6 s | 8.24 GB | 8.64 GB |

At 64K, both efforts reused 65,472 tokens and answered both questions correctly. One private 0.818 GB scratch file retained the prefix with its original tensor bytes. The model process settled to 5.933 GB at high and 5.928 GB at medium after the 64K follow-ups. The complete running service measured 6.52 GB after the short verification chats. With local weights installed and the guest running, a fresh server process returned the first short arithmetic answer in 6.05 s. First-visible latency on a fresh 64K document also includes several minutes reading the document and generating its reasoning. [Idle footprint](results/service-idle.json), [startup](results/service-readiness.jsonl).

Both efforts passed five general answer checks and six cache scenarios passed. The measurements cover one long document per effort and two distinct seeds. Scores establish behavior on these cases. The checkpoint author measured 76.8% strict HumanEval on this quantization versus 89.6% on the source weights. [Medium](results/quality-qualified-medium.json), [high](results/quality-qualified-high.json), [cache edits](results/cache-qualified.jsonl), [model-card evaluation](https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-5.4GB/blob/d470c9c15fdccf7380c401c7fd72e291d92c6b0d/README.md).

### Lower peak RAM on the same weights

At 65,536 fresh tokens the experimental MLX runtime used **8.05–8.06 GB for the whole service**, down from **8.64–8.67 GB** on the tag. Fresh input ran at **165.6 tokens/s** versus 175.8–176.1. Generated output stayed near 20.5 tokens/s. On the two matched documents, both efforts returned the same answers and reused 65,472 tokens on the follow-up. At 16K high the service used 7.40 GB versus 7.94 GB. The saving comes from releasing prior-chunk arrays earlier and recomputing identical FP16 projection weights across passes. [16K](results/r2-both-high-16384-s21.json), [64K medium](results/r2-both-medium-65536-s31.json), [64K high](results/r2-both-high-65536-s41.json).

At **98,304 fresh tokens** and medium effort, the same changes reduced whole-service peak from **9.30 to 8.69 GB**. Fresh input ran at 151.6 tok/s, generation at 18.7 tok/s, and first visible text took 663.9 s. A different question about the document took 7.4 s with 98,240 cached tokens. The full-budget replay passed as well. For short documents, an optional 6,200 MB MLX scheduling guideline brought the 16K high peak to 7.23 GB at 202.5 input tok/s. At 64K it saved only 3 MB and reduced speed, so the long-context profile uses the device default. [96K medium](results/r2-overlay-medium-98304-s31.json), [16K guideline](results/r2-overlay-limit-high-16384-s21.json), [64K guideline](results/r2-overlay-limit-medium-65536-s31.json).

The runtime check compared all 200,058 final-token logits, 248 state tensors and decoder offsets at 13 prompt shapes. Every digest matched stock. After releasing the test cases, MLX reported 5.438 GB of active allocations in both processes. These checks cover this packed model and this M4 Pro. To try the candidate alongside the installed wheel, follow the [disposable runtime recipe](.agents/skills/verify-inkling/features/long-context.md). [Stock state](results/r2-parity-stock.json), [candidate state](results/r2-parity-both.json).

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

Use the [project verifier](.agents/skills/verify-inkling/SKILL.md) to reproduce a fresh document, a distinct follow-up and an 8,192-token-budget replay. The [experiment log](log.md) and [raw measurements](results/) include the original 358-second flash-split baseline and the rejected 16-token reasoning cap.

## References and pins

- The original [00-engine](https://github.com/alesha-pro/llm.asm/tree/2a1ebaa5405aba71ff0d77da316bbf5e20a9fb82/00-engine), its [assembly HTTP server and ABI](https://github.com/alesha-pro/llm.asm/tree/2a1ebaa5405aba71ff0d77da316bbf5e20a9fb82/00-engine/runtime/http-server) and its [paged KV scheduler](https://github.com/alesha-pro/llm.asm/tree/2a1ebaa5405aba71ff0d77da316bbf5e20a9fb82/00-engine/runtime/scheduler). The Mac backend uses native MLX layer state for its checkpoints. The vendored source retains the [original MIT license](llm.asm/LICENSE).
- [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), [LookAtMyQuant runtime at 20218779](https://github.com/ShinMegamiBoson/lookatmyquant/tree/2021877957890c2e7059b8a524a8b3b3d74d0821), [flash-split weights at 5e4fec65](https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-3.9-5.6GB/tree/5e4fec653bd6de51ff10bb5e1e11b4bdbe09fb45), [5.4 GB weights at d470c9c1](https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-5.4GB/tree/d470c9c15fdccf7380c401c7fd72e291d92c6b0d) and the [original post](https://x.com/shinboson/status/2127440824640409865).
- [Apple MLX](https://github.com/ml-explore/mlx), [MLX-LM](https://github.com/ml-explore/mlx-lm), [Lima’s Rosetta support](https://lima-vm.io/docs/config/multi-arch/) and [Pi](https://pi.dev/).
- [MLX allocator measurements](https://github.com/ml-explore/mlx/blob/main/mlx/memory.h), [Inkling chunked prefill and prompt cache](https://github.com/ShinMegamiBoson/lookatmyquant/blob/2021877957890c2e7059b8a524a8b3b3d74d0821/runtime_mlx/inkling/generate.py), and [native-weight Metal attention research](https://github.com/Quorafind/inkling2-mlx).
- Apple MLX documents [KV cache updates](https://ml-explore.github.io/mlx/build/html/usage/kv_cache.html) and [file-backed tensor serialization](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.save_safetensors.html). The pinned runtime also implements [prompt-cache storage](https://github.com/ShinMegamiBoson/lookatmyquant/blob/2021877957890c2e7059b8a524a8b3b3d74d0821/runtime_mlx/prompt_cache_disk.py).
- [Inference optimisation skill, pinned](https://github.com/sybil-solutions/inference-optimisation-skill/tree/fda968e7fc1996aa23c67139c755fe541c9d4be0/skills/inference-optimisation).
- Earlier proxy runs used [Qwen 0.8B](https://huggingface.co/mlx-community/Qwen3.5-0.8B-4bit/tree/da28692b5f139cb0ec58a356b437486b7dac7462) and [Qwen 4B](https://huggingface.co/mlx-community/Qwen3.5-4B-4bit/tree/0e7ffd5c629ef7719d4cbc04069232580bfa9d9c). External Qwen comparisons on another 24 GB M4 Pro included [8K](https://omlx.ai/benchmarks/performance/839jskq0), [16K](https://omlx.ai/benchmarks/performance/yi08o4yr), [32K](https://omlx.ai/benchmarks/performance/uqjfqijq) and [64K](https://omlx.ai/benchmarks/performance/0thu77xv).
