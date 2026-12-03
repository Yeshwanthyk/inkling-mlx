# Inkling MLX

Run Inkling 2 Mini locally on Apple Silicon. The assembly server from Alexey Fateev’s `llm.asm/00-engine` handles HTTP, templates, streaming, cancellation and token accounting. LookAtMyQuant runs the model on the Mac GPU over Metal. The optional long-context server runs the x86-64 HTTP executable through Rosetta in a small Linux VM. Pi coding runs natively on macOS. The checkpoint stays on macOS.

The M4 Pro performance baseline is pinned at [m4-pro-128k-pi-v3](https://github.com/Yeshwanthyk/inkling-mlx/tree/m4-pro-128k-pi-v3). It uses the resident Inkling 2 Mini 5.4 GB checkpoint, the original assembly HTTP protocol, native Q4 global KV on Metal and a private file for exact prefix reuse. Run one listener on `http://127.0.0.1:18080/v1` with model ID `inkling-mini`. Choose the native tool server for coding or the assembly server for long-document chat.

## Chat with Pi from any directory

For coding, start the native tool server on the Mac with `bin/serve --tools` (setup below). Launch Pi **from the project you want it to work in**:

```sh
pi --model inkling-local/inkling-mini --thinking medium --tools read,ls,grep,find,bash --no-mcp
```

Pi runs the tools on the client, in your current directory. For file edits add `edit,write` to the list. Use `--thinking high` for high effort. Add `--continue` to reopen the latest session in that directory or `--resume` to choose one. Pi sends prompts to the configured loopback endpoint. The optional `--offline` flag skips Pi’s startup network operations. The benchmarks use it.

For 128K document chat, run the [assembly server](#optional-128k-assembly-server) on the Mac and point Pi at its dedicated settings directory. Replace the checkout path if you installed elsewhere. You can run this from any project:

```sh
pi --agent-dir "$HOME/code/personal/inkling-mlx/.local/pi-long" \
  --model inkling-local/inkling-mini --thinking medium --no-tools --no-mcp
```

## Set up an Apple Silicon inference host

The measured host was a 24 GB M4 Pro on macOS 26.6. The Mac runs Metal and stores the weights. The native tool server runs directly on macOS. The optional assembly server adds an Alpine guest for the upstream x86-64 HTTP executable. If another Mac already hosts Inkling, skip to [Connect a second computer](#connect-a-second-computer).

**1. Install the host tools and clone the tested setup.** These commands assume Homebrew, Git and Apple’s Command Line Tools (`xcode-select --install` if needed). The setup tag includes the installer, dependency lock and MLX patches. The weights download separately.

```sh
brew install uv
export INKLING_ROOT="$HOME/code/personal/inkling-mlx"
mkdir -p "$(dirname "$INKLING_ROOT")"
git clone --branch m4-pro-128k-pi-v3.3 https://github.com/Yeshwanthyk/inkling-mlx.git "$INKLING_ROOT"
cd "$INKLING_ROOT"
uv python install 3.12
uv venv --python 3.12 .venv
uv pip sync --python .venv/bin/python requirements.lock
```

**2. Download and verify the exact weights.** The model is Inkling 2 Mini in LookAtMyQuant’s 5.4 GB packed format. The same model download supplies the matching tokenizer. Allow disk space for the weights, Python environment, guest and temporary document checkpoints. [Pinned weight files](https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-5.4GB/tree/d470c9c15fdccf7380c401c7fd72e291d92c6b0d).

```sh
cd "$INKLING_ROOT"
model_repo=shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-5.4GB
model_rev=d470c9c15fdccf7380c401c7fd72e291d92c6b0d
.venv/bin/hf download "$model_repo" --revision "$model_rev" --local-dir models/inkling-5.4
.venv/bin/hf cache verify "$model_repo" --revision "$model_rev" --local-dir models/inkling-5.4 --fail-on-missing-files
```

**3. Start the coding endpoint.** Leave this command running in its terminal. The model stays resident while the native server runs.

```sh
"$INKLING_ROOT/bin/serve" --tools
```

**4. Register the model with Pi.** Run the following in a second terminal. Use Node.js 22.19 or newer and npm. On a fresh Homebrew installation, `brew install node` supplies both. The first registration makes Inkling available in your usual Pi configuration. The second creates a separate long-context profile and prints its absolute path. [Pi CLI](https://github.com/earendil-works/pi/tree/main/packages/coding-agent), [registration source](bin/install-pi-model).

```sh
export INKLING_ROOT="$HOME/code/personal/inkling-mlx"
npm install -g @earendil-works/pi-coding-agent@1.7.0
python3 "$INKLING_ROOT/bin/install-pi-model"
python3 "$INKLING_ROOT/bin/install-pi-model" --long-chat
curl -fsS http://127.0.0.1:18080/v1/models
pi --model inkling-local/inkling-mini --thinking medium --tools read,ls,grep,find,bash --no-mcp \
  --no-session -p 'What is 8 times 9? Reply with just the integer.'
```

The model list should contain `inkling-mini`, and Pi should answer `72`. For interactive use, drop `--no-session -p` and the test prompt. To verify the tools themselves, ask Pi to run `ls`, use `grep` to find a string in this project, and run `pwd` with `bash`. [Verified calls to all five tools](results/r4-pi-coding-tools.json). If the model is missing from Pi, rerun the registration on the computer running Pi. A connection refusal at port 18080 means the local server or SSH tunnel needs to be started.

### Monitor overlapping Pi requests

Use one coding server for all your Pi sessions. One request at a time uses the GPU. Up to eight additional requests wait in arrival order for up to five minutes each. They start tokenization and allocate model state when their turn arrives. Cancelling a Pi request releases its place. Streaming, tool calls and normal replies share the same queue.

```sh
curl -fsS http://127.0.0.1:18080/health
```

For example, `"active": 1, "waiting": 2` means one request is generating or preparing its prompt and two are queued. `"active": 0, "waiting": 0` is an idle model. A full queue or an expired wait returns HTTP 503 with the specific reason. Wait for the depth to drop, then retry the failed turn. The setup tag in step 1 includes this behavior in `bin/serve --tools`. [Overlapping streaming and non-streaming requests](results/pi-tools-overlap.json).

### Optional 128K assembly server

To serve long-document chat through `llm.asm/00-engine`, first stop the native tool server with Ctrl-C in its terminal. Install Lima, NASM and the LLVM ELF linker on the Mac. If Rosetta is missing, run `softwareupdate --install-rosetta` and follow its prompt. In the checkout, build the long-context executable and prepare its pinned MLX runtime. [Lima Rosetta support](https://lima-vm.io/docs/config/multi-arch/).

```sh
cd "$INKLING_ROOT"
brew install lima nasm lld
make -C llm.asm/00-engine/runtime/http-server LD="$(brew --prefix lld)/bin/ld.lld" build/asm-llm-server-long
bin/prepare-runtime
limactl start --name=llm-asm-mlx --vm-type=vz --rosetta --memory=0.375 --cpus=2 \
  --disk=4 --mount-none --tty=false \
  --set '.containerd.system=false | .containerd.user=false' template:alpine
limactl shell --workdir /tmp llm-asm-mlx sudo apk add socat
bin/serve --low-ram
```

Create the guest and install `socat` once. Subsequent launches need only `"$INKLING_ROOT/bin/serve" --low-ram`. Use the long-context Pi command above. To go back to coding, stop the assembly server and start `"$INKLING_ROOT/bin/serve" --tools`.

### Model and client configuration

| Setting | Value |
| --- | --- |
| OpenAI-compatible base URL and wire model ID | `http://127.0.0.1:18080/v1` and `inkling-mini` |
| Pi provider/model selector | `inkling-local/inkling-mini`, API `openai-completions`, placeholder API key `local` |
| Weights and tokenizer | `models/inkling-5.4` at revision `d470c9c15fdccf7380c401c7fd72e291d92c6b0d` |
| Runtime | Python 3.12, MLX and MLX Metal 0.32.5, MLX-LM 0.32.2, Transformers 5.25.1, LookAtMyQuant at `2021877957890c2e7059b8a524a8b3b3d74d0821`. Coding uses the pinned wheel. Assembly `--low-ram` adds two verified patches |
| Native coding server | 73,728-token total context, batch size 1, 64-token prefill, one prompt-cache entry, 0 MB reusable MLX allocator cache, up to 8 waiting requests |
| Pinned assembly server | Global Q4 KV, 64-token prefill chunks, 0 MB reusable MLX allocator cache, 1,536 decimal MB logical prefix budget, private temporary-file checkpoints |
| Reasoning and generation | Medium or high, temperature 0, up to 8,192 generated tokens including reasoning. Pi sends the limit as `max_tokens` |
| Usual Pi configuration | `~/.pi/agent/models.json` unless `PI_CODING_AGENT_DIR` is set. 73,728-token estimate window |
| Dedicated long-context Pi profile | `.local/pi-long/{models,settings}.json` under the checkout. Estimate window 180,224, HTTP idle timeout 1,860,000 ms, compaction reserve 4,096 tokens |

Pi estimates long prompts before the server tokenizes them. On the verified archive the larger estimate window let Pi send **131,072 actual input tokens** and still request all 8,192 output tokens. Run one server per Mac and connect multiple Pi sessions to it. The assembly endpoint serves one generation at a time. [Pi 128K verification](results/r3-pi-medium-131072-s31.json), [dependency lock](requirements.lock).

### Connect a second computer

Pi can run on another Mac, Linux or Windows computer with Node, npm and an SSH client. Start the server on the Apple Silicon host as above. On the client, replace `you@your-mac` with an SSH login that can reach that host. Keep the tunnel open:

```sh
ssh -NT -o ExitOnForwardFailure=yes \
  -L 127.0.0.1:18080:127.0.0.1:18080 you@your-mac
```

In another client terminal, clone the same setup tag, install Pi 1.7.0 and run the registrations from step 4 on **the client**. Python 3 is needed for registration. On a Windows client, use your checkout path in place of the shell variable in those commands. Those scripts use only Python’s standard library. On Windows, `py -3 path/to/bin/install-pi-model` also works. The tunnel uses the provider's normal loopback address. Weights, Metal, Lima and the document checkpoints stay on the host. Run the same model-list and arithmetic checks on the client.

Pi’s file and shell tools act on the client’s working directory. With a Windows client, make a Bash-compatible shell available for the `bash` tool (for example Git Bash or a WSL environment). The recorded tool checks used macOS. [Pi tool smoke test](results/r4-pi-shell-tools.json).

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

After installing the locked environment, run this from the checkout root:

```sh
bin/prepare-runtime
bin/serve --low-ram
```

To release the model between chats, run `INKLING_IDLE_SECONDS=60 bin/serve --low-ram`. After a quiet minute the same endpoint keeps the saved document and reloads model weights when another request arrives. This option applies to the assembly chat endpoint. [Idle verification](.agents/skills/verify-inkling/features/cache.md#idle-unload-and-return-to-a-chat).

The preparation command verifies the installed wheel, applies both tracked patches to a private copy, and checks the result before publishing it. Re-running it verifies the existing copy. [Runtime profile](results/r3-live-profile.json).

### Keep several long documents on SSD (experimental)

Start the assembly server with two retention limits to keep exact checkpoints for different chats. This example allows 16 decimal MB of retained token IDs, L18 state and in-memory tensor payloads, plus 4 GB of private checkpoint files across up to four entries. The limits cover parked checkpoints. The model, active request, Python objects and macOS file cache consume additional memory.

```sh
bin/serve --low-ram --inkling-prefix-cache-mb 16 --inkling-prefix-disk-mb 4000
```

The server closes a file when its checkpoint is evicted or the server exits. If a file write fails, the request continues and that checkpoint is skipped. CPU tests cover both quotas, exact tensor restore, eviction and storage failures. The two-document 64K Pi run is pending. Use the single-budget profile above to reproduce the published performance numbers. [Cache checks](llm.asm/00-engine/tests/test_inkling_cache_state.py), [two-session verification command](.agents/skills/verify-inkling/features/cache.md#two-unrelated-pi-chats).

## Reproduce

With the assembly server running, execute these checks from the checkout root:

```sh
.venv/bin/python llm.asm/00-engine/tests/bench_mlx_http.py --family inkling \
  --model models/inkling-5.4 --model-id inkling-mini --url http://127.0.0.1:18080 \
  --prompt-tokens 16384 --seed 21 --effort high --max-tokens 2048 --follow-up
.venv/bin/python llm.asm/00-engine/tests/test_inkling_cache.py
```

Use the [project verifier](.agents/skills/verify-inkling/SKILL.md) to reproduce a fresh document, a distinct follow-up and an 8,192-token-budget replay. The [experiment log](log.md) and [raw measurements](results/) include the original 358-second flash-split baseline and the rejected 16-token reasoning cap.

For checkpoint sizing, multiple Pi chats and compaction, see the [multi-chat cache research](results/multi-chat-cache-research.md).

## References and pins

- The original [00-engine](https://github.com/alesha-pro/llm.asm/tree/2a1ebaa5405aba71ff0d77da316bbf5e20a9fb82/00-engine), its [assembly HTTP server and ABI](https://github.com/alesha-pro/llm.asm/tree/2a1ebaa5405aba71ff0d77da316bbf5e20a9fb82/00-engine/runtime/http-server) and its [paged KV scheduler](https://github.com/alesha-pro/llm.asm/tree/2a1ebaa5405aba71ff0d77da316bbf5e20a9fb82/00-engine/runtime/scheduler). The Mac backend uses native MLX layer state for its checkpoints. The vendored source retains the [original MIT license](llm.asm/LICENSE).
- [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), [LookAtMyQuant runtime at 20218779](https://github.com/ShinMegamiBoson/lookatmyquant/tree/2021877957890c2e7059b8a524a8b3b3d74d0821), [flash-split weights at 5e4fec65](https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-3.9-5.6GB/tree/5e4fec653bd6de51ff10bb5e1e11b4bdbe09fb45), [5.4 GB weights at d470c9c1](https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-5.4GB/tree/d470c9c15fdccf7380c401c7fd72e291d92c6b0d) and the [original post](https://x.com/shinboson/status/2127440824640409865).
- [Apple MLX](https://github.com/ml-explore/mlx), [MLX-LM](https://github.com/ml-explore/mlx-lm), [Lima’s Rosetta support](https://lima-vm.io/docs/config/multi-arch/) and [Pi](https://pi.dev/).
- [MLX allocator measurements](https://github.com/ml-explore/mlx/blob/main/mlx/memory.h), [Inkling chunked prefill and prompt cache](https://github.com/ShinMegamiBoson/lookatmyquant/blob/2021877957890c2e7059b8a524a8b3b3d74d0821/runtime_mlx/inkling/generate.py), and [native-weight Metal attention research](https://github.com/Quorafind/inkling2-mlx).
- Apple MLX documents [KV cache updates](https://ml-explore.github.io/mlx/build/html/usage/kv_cache.html) and [file-backed tensor serialization](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.save_safetensors.html). The pinned runtime also implements [prompt-cache storage](https://github.com/ShinMegamiBoson/lookatmyquant/blob/2021877957890c2e7059b8a524a8b3b3d74d0821/runtime_mlx/prompt_cache_disk.py).
- [Inference optimisation skill, pinned](https://github.com/sybil-solutions/inference-optimisation-skill/tree/fda968e7fc1996aa23c67139c755fe541c9d4be0/skills/inference-optimisation).
- Earlier proxy runs used [Qwen 0.8B](https://huggingface.co/mlx-community/Qwen3.5-0.8B-4bit/tree/da28692b5f139cb0ec58a356b437486b7dac7462) and [Qwen 4B](https://huggingface.co/mlx-community/Qwen3.5-4B-4bit/tree/0e7ffd5c629ef7719d4cbc04069232580bfa9d9c). External Qwen comparisons on another 24 GB M4 Pro included [8K](https://omlx.ai/benchmarks/performance/839jskq0), [16K](https://omlx.ai/benchmarks/performance/yi08o4yr), [32K](https://omlx.ai/benchmarks/performance/uqjfqijq) and [64K](https://omlx.ai/benchmarks/performance/0thu77xv).
