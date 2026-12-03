# Inkling MLX

Run Inkling 2 Mini on an Apple Silicon Mac and connect Pi from any project. One native MLX server handles coding tools, long prompts and exact document checkpoints. All Pi sessions share one model on the GPU. The upstream assembly HTTP server remains available to reproduce the original measurements.

## Chat with Pi from any directory

After the one-time setup below, start `bin/serve` on the Mac. In the project where Pi should run its tools, use:

```sh
pi --model inkling-local/inkling-mini --thinking medium --tools read,ls,grep,find,bash --no-mcp
```

Use the same command for a long document. Pi runs tools on the client in its current directory and sends tool results to Inkling. Add `edit,write` if you want it to modify files. Use `--thinking high` for high effort, `--continue` for the most recent session in the directory, or `--resume` to choose an earlier session. For text-only chat, use `--no-tools`. Existing sessions created with a different `--agent-dir` remain in that directory.

## Set up an Apple Silicon inference host

The measured host was a 24 GB M4 Pro on macOS 26.6. The Mac runs Metal and stores the weights. The native tool server runs directly on macOS. The optional assembly comparison adds an Alpine guest for the upstream x86-64 HTTP executable. If another Mac already hosts Inkling, skip to [Connect a second computer](#connect-a-second-computer).

**1. Install the host tools and clone the tested setup.** These commands assume Homebrew, Git and Apple’s Command Line Tools (`xcode-select --install` if needed). The setup tag includes the installer, dependency lock and MLX patches. The weights download separately.

```sh
brew install uv
export INKLING_ROOT="$HOME/code/personal/inkling-mlx"
mkdir -p "$(dirname "$INKLING_ROOT")"
git clone --branch m4-pro-unified-pi-v4 https://github.com/Yeshwanthyk/inkling-mlx.git "$INKLING_ROOT"
cd "$INKLING_ROOT"
uv python install 3.12
uv venv --python 3.12 .venv
uv pip sync --python .venv/bin/python requirements.lock
```

**2. Download and verify the exact weights.** The model is Inkling 2 Mini in LookAtMyQuant’s 5.4 GB packed format. The same model download supplies the matching tokenizer. Allow disk space for the weights, Python environment, and temporary document checkpoints. [Pinned weight files](https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-5.4GB/tree/d470c9c15fdccf7380c401c7fd72e291d92c6b0d).

```sh
cd "$INKLING_ROOT"
model_repo=shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-5.4GB
model_rev=d470c9c15fdccf7380c401c7fd72e291d92c6b0d
.venv/bin/hf download "$model_repo" --revision "$model_rev" --local-dir models/inkling-5.4
.venv/bin/hf cache verify "$model_repo" --revision "$model_rev" --local-dir models/inkling-5.4 --fail-on-missing-files
```

**3. Prepare the pinned runtime and start Inkling.** Leave this command running in its terminal. The model stays resident while the native server runs.

```sh
"$INKLING_ROOT/bin/prepare-runtime"
"$INKLING_ROOT/bin/serve"
```

**4. Register the model with Pi.** Run the following in a second terminal. Use Node.js 22.19 or newer and npm. On a fresh Homebrew installation, `brew install node` supplies both. Register once in your usual Pi configuration. Rerunning upgrades the previous stock model entry and preserves other providers, customized settings and sessions. [Pi CLI](https://github.com/earendil-works/pi/tree/main/packages/coding-agent), [registration source](bin/install-pi-model).

```sh
export INKLING_ROOT="$HOME/code/personal/inkling-mlx"
npm install -g @earendil-works/pi-coding-agent@1.7.0
python3 "$INKLING_ROOT/bin/install-pi-model"
curl -fsS http://127.0.0.1:18080/v1/models
pi --model inkling-local/inkling-mini --thinking medium --tools read,ls,grep,find,bash --no-mcp \
  --no-session -p 'What is 8 times 9? Reply with just the integer.'
```

The model list should contain `inkling-mini`, and Pi should answer `72`. For interactive use, drop `--no-session -p` and the test prompt. To verify the tools themselves, ask Pi to run `ls`, use `grep` to find a string in this project, and run `pwd` with `bash`. [Verified calls to all five tools](results/native-pi-coding-tools.json). If the model is missing from Pi, rerun the registration on the computer running Pi. A connection refusal at port 18080 means the local server or SSH tunnel needs to be started.

### Monitor overlapping Pi requests

Use one coding server for all your Pi sessions. One request at a time uses the GPU. Up to eight additional requests wait in arrival order for up to five minutes each. They start tokenization and allocate model state when their turn arrives. Cancelling a Pi request releases its place. Streaming, tool calls and normal replies share the same queue.

```sh
curl -fsS http://127.0.0.1:18080/health
```

For example, `"active": 1, "waiting": 2` means one request is generating or preparing its prompt and two are queued. `"active": 0, "waiting": 0` is an idle model. A full queue or an expired wait returns HTTP 503 with the specific reason. Wait for the depth to drop, then retry the failed turn. The setup tag in step 1 includes this behavior in `bin/serve`. [Overlapping streaming and non-streaming requests](results/pi-tools-overlap.json).

### Optional assembly reference server

To reproduce the earlier measurements through `llm.asm/00-engine`, first stop the native tool server with Ctrl-C in its terminal. Install Lima, NASM and the LLVM ELF linker on the Mac. If Rosetta is missing, run `softwareupdate --install-rosetta` and follow its prompt. In the checkout, build the long-context executable and prepare its pinned MLX runtime. [Lima Rosetta support](https://lima-vm.io/docs/config/multi-arch/).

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

Create the guest and install `socat` once. Subsequent launches need only `"$INKLING_ROOT/bin/serve" --low-ram`. Use Pi with `--no-tools` for this comparison. Start `"$INKLING_ROOT/bin/serve"` to resume native serving.

### Model and client configuration

| Setting | Value |
| --- | --- |
| OpenAI-compatible base URL and wire model ID | `http://127.0.0.1:18080/v1` and `inkling-mini` |
| Pi provider/model selector | `inkling-local/inkling-mini`, API `openai-completions`, placeholder API key `local` |
| Weights and tokenizer | `models/inkling-5.4` at revision `d470c9c15fdccf7380c401c7fd72e291d92c6b0d` |
| Runtime | Python 3.12, MLX and MLX Metal 0.32.5, MLX-LM 0.32.2, Transformers 5.25.1, LookAtMyQuant at `2021877957890c2e7059b8a524a8b3b3d74d0821`. The native server and assembly reference both use the qualified runtime built by `bin/prepare-runtime` |
| Native Pi server | One active request, 64-token prefill chunks, global Q4 KV, 16 MB retained RAM payloads and 4 GB private checkpoint files across up to four entries, 0 MB reusable MLX allocator cache, up to eight waiting requests |
| Pinned assembly server | Global Q4 KV, 64-token prefill chunks, 0 MB reusable MLX allocator cache, 1,536 decimal MB logical prefix budget, private temporary-file checkpoints |
| Reasoning and generation | Medium or high, temperature 0, up to 8,192 generated tokens including reasoning. Pi sends the limit as `max_tokens` |
| Pi configuration | `~/.pi/agent/models.json` unless `PI_CODING_AGENT_DIR` is set. Estimate window 180,224 and output allowance 8,192. Registration preserves your existing compaction and timeout settings. |

Pi estimates long prompts before the server tokenizes them. On the verified archive the larger estimate window let Pi send **131,072 actual input tokens** and still request all 8,192 output tokens. Run one server per Mac and connect multiple Pi sessions to it. The assembly endpoint serves one generation at a time. [Pi 128K verification](results/r3-pi-medium-131072-s31.json), [dependency lock](requirements.lock).

### Connect a second computer

Pi can run on another Mac, Linux or Windows computer with Node, npm and an SSH client. Start the server on the Apple Silicon host as above. On the client, replace `you@your-mac` with an SSH login that can reach that host. Keep the tunnel open:

```sh
ssh -NT -o ExitOnForwardFailure=yes \
  -L 127.0.0.1:18080:127.0.0.1:18080 you@your-mac
```

In another client terminal, clone the same setup tag, install Pi 1.7.0 and run the registration from step 4 on **the client**. Python 3 is needed for registration. On a Windows client, use your checkout path in place of the shell variable in those commands. Those scripts use only Python’s standard library. On Windows, `py -3 path/to/bin/install-pi-model` also works. The tunnel uses the provider's normal loopback address. Weights, Metal and the document checkpoints stay on the host. Run the same model-list and arithmetic checks on the client.

Pi’s file and shell tools act on the client’s working directory. With a Windows client, make a Bash-compatible shell available for the `bash` tool (for example Git Bash or a WSL environment). The recorded tool checks used macOS. [Pi tool smoke test](results/r4-pi-shell-tools.json).

## M4 Pro performance

### Native Pi with tools

On a 24 GB M4 Pro, Pi sent 131,072 fresh tokens with the read tool enabled, medium reasoning and an 8,192-token output allowance. Inkling returned all three passkeys. It then read a new marker from a file in 16.1 seconds and answered a different archive question in 10.6 seconds. Both later turns started with at least 131,008 tokens cached. [Pi turns and individual requests](results/native-pi-tools-131072-s31.json).

The cold prefill took 1,150.6 seconds (113.9 input tokens/s). The complete first answer took 19m 44s, including an intermediate tool call. Generated output ran at 16.3–17.2 tokens/s across the conversation. Model-process physical footprint was 5.80 GB before the trial, peaked at 7.57 GB and ended at 5.83 GB. macOS reported warning memory pressure in 5,426 of 6,020 samples. This single run establishes functional behavior. For comparison, the 4K tool-and-recall trial read 180.4 fresh input tokens/s. [128K receipt](results/native-pi-tools-131072-s31.json), [4K receipt](results/native-pi-tools-4096-s31-reserve.json).

### Assembly reference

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

On the prepared Mac, `bin/serve --low-ram` starts the assembly HTTP endpoint with the qualified MLX runtime. The `.local/qualified-runtime` directory identifies the copy used on this checkout. Plain `bin/serve` and the compatible `bin/serve --tools` command start the native Pi endpoint.

After installing the locked environment, run this from the checkout root:

```sh
bin/prepare-runtime
bin/serve --low-ram
```

To release the model between chats, run `INKLING_IDLE_SECONDS=60 bin/serve --low-ram`. After a quiet minute the same endpoint keeps the saved document and reloads model weights when another request arrives. This option applies to the assembly chat endpoint. [Idle verification](.agents/skills/verify-inkling/features/cache.md#idle-unload-and-return-to-a-chat).

The preparation command verifies the installed wheel, applies both tracked patches to a private copy, and checks the result before publishing it. Re-running it verifies the existing copy. [Runtime profile](results/r3-live-profile.json).

### Keep several long documents on SSD (experimental)

On the native endpoint, a 4 GB SSD budget can hold two independent 128K checkpoints or four 64K checkpoints of the measured sizes. Pi clients share the model. The separate 16 MB RAM limit covers retained token IDs, L18 state and short in-memory checkpoints. Model weights, the active request and macOS file caching have their own memory costs.

Choose a smaller SSD budget for a one-off document. For example, `bin/serve --inkling-prefix-disk-mb 1000` can retain one measured 64K checkpoint (818 MB). It skips the 128K checkpoint (1,422 MB), so a subsequent question on that document needs a fresh prefill. `bin/serve --no-prefix-cache` uses zero storage for parked checkpoints. Both options preserve the model, attention window and reasoning settings.

The 128K file contained 1,208 MB of global Q4 attention keys, values and scales, 210 MB of sliding-window state and 3.85 MB of convolution state and headers. On the actual synthetic Pi checkpoint, Zstandard level 3 reduced 1,421,528,372 bytes to 1,231,509,462 bytes (13.37%). Compression took 1.82 s. Decompression and a SHA-256 check against the original took 1.12 s. Three such compressed checkpoints would fit within 4 GB. The live server uses uncompressed safetensors. This offline measurement covers disk size and codec time. [128K byte inventory and codec measurements](results/native-pi-checkpoint-size-131072.json), [4K reproduction](results/native-checkpoint-size-4096.json).

To reproduce the separate RAM and file limits on the assembly reference:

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

## What to reuse from llm.asm

The seven directories are independent projects. The Mac build already carries the HTTP transport and engine protocol from `00-engine` as its reference. The next two areas worth evaluating for Inkling are:

- **Shared prefix pages in 00-engine.** The upstream native self-test passed under Rosetta for page allocation, pinning, copy-on-write, rollback and exhaustion. [Test receipt](results/upstream-scheduler-native.json). The scheduler stores 16 tokens per page. Two chat branches can share complete pages and copy the last partial page on a write. An MLX trial should fork a shared document into two tails long enough to advance the checkpoint (512 tokens), switch back to the first branch, then repeat with unrelated documents. Measure process RAM, bytes retained and time to return to each chat. Inkling needs its convolution and sliding-window state at the branch point too. [Upstream scheduler](https://github.com/alesha-pro/llm.asm/blob/cb3d23cc96f0e5e1274bc9c92691125b34b912f4/00-engine/runtime/scheduler/README.md)
- **Parity tests in 01-qwen3-inference.** Its Linux x86-64 Qwen runner checks tokenization and model output against a reference. The same test design can catch numerical changes when tuning Metal kernels. Keep prompt processing and output generation rates separate when comparing runs. [Qwen inference](https://github.com/alesha-pro/llm.asm/blob/cb3d23cc96f0e5e1274bc9c92691125b34b912f4/01-qwen3-inference/README.md)

The remaining projects target a bootable x86 OS (02), Mini-GPT training (03), hypervisor recovery (04), a Linux eBPF classifier (05), and an OS that generates applications (06). The native Pi setup requires only the model, the qualified MLX runtime and Pi. [Upstream project index](https://github.com/alesha-pro/llm.asm/blob/cb3d23cc96f0e5e1274bc9c92691125b34b912f4/README.md#projects)

## References and pins

- The original [00-engine](https://github.com/alesha-pro/llm.asm/tree/2a1ebaa5405aba71ff0d77da316bbf5e20a9fb82/00-engine), its [assembly HTTP server and ABI](https://github.com/alesha-pro/llm.asm/tree/2a1ebaa5405aba71ff0d77da316bbf5e20a9fb82/00-engine/runtime/http-server) and its [paged KV scheduler](https://github.com/alesha-pro/llm.asm/tree/2a1ebaa5405aba71ff0d77da316bbf5e20a9fb82/00-engine/runtime/scheduler). The Mac backend uses native MLX layer state for its checkpoints. The vendored source retains the [original MIT license](llm.asm/LICENSE).
- [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), [LookAtMyQuant runtime at 20218779](https://github.com/ShinMegamiBoson/lookatmyquant/tree/2021877957890c2e7059b8a524a8b3b3d74d0821), [flash-split weights at 5e4fec65](https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-3.9-5.6GB/tree/5e4fec653bd6de51ff10bb5e1e11b4bdbe09fb45), [5.4 GB weights at d470c9c1](https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-5.4GB/tree/d470c9c15fdccf7380c401c7fd72e291d92c6b0d) and the [original post](https://x.com/shinboson/status/2127440824640409865).
- [Apple MLX](https://github.com/ml-explore/mlx), [MLX-LM](https://github.com/ml-explore/mlx-lm), [Lima’s Rosetta support](https://lima-vm.io/docs/config/multi-arch/) and [Pi](https://pi.dev/).
- [MLX allocator measurements](https://github.com/ml-explore/mlx/blob/main/mlx/memory.h), [Inkling chunked prefill and prompt cache](https://github.com/ShinMegamiBoson/lookatmyquant/blob/2021877957890c2e7059b8a524a8b3b3d74d0821/runtime_mlx/inkling/generate.py), and [native-weight Metal attention research](https://github.com/Quorafind/inkling2-mlx).
- Apple MLX documents [KV cache updates](https://ml-explore.github.io/mlx/build/html/usage/kv_cache.html) and [file-backed tensor serialization](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.save_safetensors.html). The pinned runtime also implements [prompt-cache storage](https://github.com/ShinMegamiBoson/lookatmyquant/blob/2021877957890c2e7059b8a524a8b3b3d74d0821/runtime_mlx/prompt_cache_disk.py).
- [Inference optimisation skill, pinned](https://github.com/sybil-solutions/inference-optimisation-skill/tree/fda968e7fc1996aa23c67139c755fe541c9d4be0/skills/inference-optimisation).
- Earlier proxy runs used [Qwen 0.8B](https://huggingface.co/mlx-community/Qwen3.5-0.8B-4bit/tree/da28692b5f139cb0ec58a356b437486b7dac7462) and [Qwen 4B](https://huggingface.co/mlx-community/Qwen3.5-4B-4bit/tree/0e7ffd5c629ef7719d4cbc04069232580bfa9d9c). External Qwen comparisons on another 24 GB M4 Pro included [8K](https://omlx.ai/benchmarks/performance/839jskq0), [16K](https://omlx.ai/benchmarks/performance/yi08o4yr), [32K](https://omlx.ai/benchmarks/performance/uqjfqijq) and [64K](https://omlx.ai/benchmarks/performance/0thu77xv).
