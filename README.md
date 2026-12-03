# Inkling MLX

Run Inkling 2 Mini locally on Apple Silicon. The assembly server from Alexey Fateev’s `llm.asm/00-engine` handles HTTP, templates, streaming, cancellation and token accounting. LookAtMyQuant runs the model on the Mac GPU over Metal. A small Linux VM runs the x86-64 HTTP executable through Rosetta. The checkpoint stays on macOS.

The M4 Pro release is pinned at [m4-pro-128k-pi-v3](https://github.com/Yeshwanthyk/inkling-mlx/tree/m4-pro-128k-pi-v3). It uses the resident Inkling 2 Mini 5.4 GB checkpoint, the original assembly HTTP protocol, native Q4 global KV on Metal and a private file for exact prefix reuse. The prepared Mac runs one assembly listener in the `inkling-local` tmux session on `http://127.0.0.1:18080/v1` with model ID `inkling-mini`.

## Use Inkling in Pi

On the prepared Mac, start a long-context chat from this checkout:

```sh
pi --offline --agent-dir "$PWD/.local/pi-long" --no-tools --no-mcp --model inkling-local/inkling-mini --thinking medium
```

Use `--thinking high` for high effort. If the server has stopped, run `bin/serve --low-ram` in another terminal. On a fresh checkout, follow the installation and [runtime preparation](#low-ram-runtime), then run `bin/install-pi-model --long-chat`. This creates a dedicated Pi profile with a 180,224-token estimate window. On the tested archive that gives Pi enough headroom to send 131,072 actual input tokens and request all 8,192 output tokens. Token estimates vary with document content. The profile gives local prefills 31 minutes of HTTP idle time and reserves 4,096 tokens for automatic history compaction. Long replies can still trigger compaction. [Pi settings](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/settings.md#network-and-retries).

For coding tools, stop the assembly listener and run `bin/serve --tools`, then use `bin/install-pi-model` and `pi --model inkling-local/inkling-mini --thinking high`. This separate native endpoint provides function calls and a 73,728-token total window. A real Pi read-tool request retrieved a fresh marker from a local file. [Tool verification](results/pi-read-tool.json).

## M4 Pro performance

Single-user runs on a 24 GiB M4 Pro with macOS 26.6. A fresh document starts with zero cached tokens. The next request asks about a separate middle-of-document fact. First visible text includes thinking time. Peak memory sums simultaneous macOS physical-footprint samples for the model process, HTTP VM, Lima and SSH. Memory uses decimal GB. The matched HTTP runs allow 2,048 generated tokens. The fresh high-effort 64K case used the full allowance and returned the three requested codes. Pi uses an 8,192-token allowance.

| Fresh input | Reasoning | Fresh input tok/s | Generated tok/s | First visible | Follow-up visible | Whole service peak |
|---:|---|---:|---:|---:|---:|---:|
| [16,384](results/r3-direct-pace-high-16384-s21.json) | high | 179.9 | 24.5 | 108.0 s | 5.0 s | 7.10 GB |
| [65,536](results/r3-direct-pace-medium-65536-s31.json) | medium | 153.1 | 20.6 | 441.2 s | 6.2 s | 7.56 GB |
| [65,536](results/r3-direct-pace-high-65536-s41.json) | high | 153.0 | 20.4 | 524.7 s | 8.9 s | 7.52 GB |
| [131,072](results/r3-direct-pace-medium-131072-s31.json) | medium | 128.1 | 17.6 | 1045.3 s | 7.4 s | 8.28 GB |

At 64K the original profile peaked at 8.67 GB for medium and 8.64 GB for high, versus 7.56 and 7.52 GB here. It read 176 fresh input tok/s versus 153 on the lower-RAM profile. Both fresh/follow-up answers and their reasoning-token counts matched at both efforts. The new profile recomputes identical projection weights, limits queued prefill work and writes directly from the paused decoder. [Original medium](results/pinned-medium-65536-s31.json), [original high](results/pinned-high-65536-s41.json), [controlled experiments](log.md).

At 128K medium, a single 1.422 GB temporary file retained 131,008 tokens. A different HTTP question hit that checkpoint in 7.40 s and a replay with the full 8,192-token output allowance returned the three passkeys in 23.10 s. The fresh question took 17m 25s. The configured file budget is 1,536 decimal MB, allocated as documents arrive. Keep the server running to reuse a document. A restart closes its private cache file. Editing the document before the saved prefix can require a fresh read. With the guest already running, a new server process answered a short arithmetic question in 6.55 s. The live service measured 6.59 GB after short chats. [128K HTTP results](results/r3-direct-pace-medium-131072-s31.json), [live idle footprint](results/r3-live-idle.json).

Pi 1.7.0 also sent exactly 131,072 fresh tokens. At medium reasoning its complete first answer took 1042.2 s. Resuming the same Pi session retrieved a different fact in 7.2 s with 131,008 cached tokens. Replaying the original document took 13.6 s. Pi times include CLI startup and the complete answer. The model process peaked at 7.77 GB. The entire service used 6.46 GB after replay. All three requests asked for 8,192 output tokens. [Live Pi conversation](results/r3-pi-medium-131072-s31.json), [Pi process samples](results/r3-pi-medium-131072-s31-process.json), [post-conversation service footprint](results/r3-live-after-128k.json).

The long Pi benchmark uses a fixed system message and disables tools, extensions and repository instructions to make the input count reproducible. Interactive chats can have a different prompt overhead.

The numerical verifier compared all 200,058 final-token logits, 248 decoder-state tensors and logical offsets at 15 input lengths. A separate 4,097-token case compared uninterrupted prefill with a checkpointed prefill and a restored replay. Six real cache-edit cases and five general questions per reasoning level also passed. These checks cover the pinned quantization and tested prompts. The model author reports 76.8% strict HumanEval on this quantization and 89.6% on its source weights. [Numerical checks](results/r3-qualified-checkpoint-parity.json), [cache edits](results/r3-live-cache.jsonl), [medium](results/r3-live-answers-medium.json), [high](results/r3-live-answers-high.json), [model-card evaluation](https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-5.4GB/blob/d470c9c15fdccf7380c401c7fd72e291d92c6b0d/README.md).

Historical pins and comparisons include the [64K assembly baseline](https://github.com/Yeshwanthyk/inkling-mlx/tree/m4-pro-64k-ram-v1), the [96K runtime](https://github.com/Yeshwanthyk/inkling-mlx/tree/m4-pro-96k-http-v2), and the [full decision log](results/decisions.tsv).

## Low-RAM runtime

On the prepared Mac, `bin/serve --low-ram` starts the assembly HTTP endpoint with the qualified MLX runtime. The `.local/qualified-runtime` directory identifies the copy used on this checkout. Plain `bin/serve` uses the Python environment's runtime. The `--tools` command uses the native tool server.

For a fresh checkout, install the locked environment in the next section, then run these commands once. They patch a copy of the pinned package. The second patch limits outstanding GPU work during prefill. The assembly adapter saves the exact live decoder state into a private file.

```sh
root="$PWD"
mkdir -p .local
variant=$(mktemp -d "$root/.local/runtime.XXXXXX")
package=$(.venv/bin/python -I -c 'import importlib.util as u; from pathlib import Path; print(Path(u.find_spec("runtime_mlx").origin).parent)')
cp -R "$package" "$variant/runtime_mlx"
(cd "$variant" && patch -p1 < "$root/results/r2-prefill-experiment.patch" && patch -p1 < "$root/results/r3-pace.patch") &&
  test ! -e "$root/.local/qualified-runtime" && ln -s "$variant" "$root/.local/qualified-runtime"
bin/serve --low-ram
```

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
