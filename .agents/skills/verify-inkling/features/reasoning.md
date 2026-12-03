# Reasoning

Inkling answers arithmetic, ordering, Python evaluation, instruction following and reading questions.

**Behaviors.** R1 tests exact answers at medium. R2 repeats the same questions at high. R3 exercises the Pi plain-chat client at its selected effort.

**User entry points.** The chat API accepts `reasoning_effort`. Pi sends the effort on its local model.

**Drive.** Against the manual server, run each from the checkout root.

```sh
.venv/bin/python .agents/skills/verify-inkling/scripts/answers.py --effort medium > .local/verify-medium.json
.venv/bin/python .agents/skills/verify-inkling/scripts/answers.py --effort high > .local/verify-high.json
pi --no-tools --no-mcp --no-session --model inkling-local/inkling-mini --thinking high -p 'What is the capital of Japan? Reply with just the city name.'
```

**Proof.** Five expected values per effort, a normal stop for each answer, and Tokyo through Pi. The JSON contains the final visible answers. Exercise the full output-budget boundary by adding `--max-tokens 8192`; even a short correct answer proves the assembly parser and native MLX adapter both accepted it. Keep model reasoning private.

**Gotchas.** The historical 16-token thinking cap changes answers. The server reserves at most 64 tokens near the end of the caller’s output budget for a visible answer. Identical answers on five examples only establish parity on those examples.

## Native Pi document and tools

Start `bin/serve`, register the standard provider with `bin/install-pi-model`, and choose a fresh output file. The read tool stays enabled from the first message. The verifier sends an exact-length archive, checks three codes, asks Pi to read a random marker from a temporary file, and asks for a different fact from the archive after the tool round trip. It checks the actual tool result, final answers and reused token counts. Use 4,096 tokens for a quick check and 131,072 for a dedicated GPU run. If the native server log is available, add `--server-log PATH` to record its prefill time, output rate and allocator peak.

A Pi turn can issue several HTTP requests. Use `fresh.requests[0]` for cold input length, cache hits and prefill time. The top-level `fresh.wall_s` covers the complete turn, including any tool continuations. Run `.venv/bin/python llm.asm/00-engine/tests/test_pi_tool_usage.py` to replay the 128K run's usage events without loading a model.

```sh
.venv/bin/python .agents/skills/verify-inkling/scripts/pi_context.py --read-tool \
  --tokens 4096 --seed 31 --effort medium --out .local/verify-native-tools-4k.json
```

For a coding-agent check, launch `bin/serve` as the only server, then run `python3 .agents/skills/verify-inkling/scripts/pi_read.py --out .local/verify-pi-read.json`. The verifier creates a new marker in a temporary file and asks Pi to read it. A pass requires a real read-tool invocation, the marker in the tool response and the marker in the final answer. The temporary directory is removed after the drive.

## Assembly reference

For the historical reference, launch the assembly service. The legacy isolated profile is available via `bin/install-pi-model --long-chat`. Run the command below with a fresh seed on a server that has not seen that document. It calibrates the installed Pi client's system-message overhead, streams the prompt over stdin and checks the exact input length and strict ordered recall on a fresh request and replay. A second Pi invocation resumes the same temporary session, asks about a different fact in the middle, and must report reuse of the document. The output records public answers, cached tokens and wall time through the CLI.

```sh
.venv/bin/python .agents/skills/verify-inkling/scripts/pi_context.py \
  --tokens 131072 --seed 31 --effort medium --agent-dir .local/pi-long --server-log .local/local.log --out .local/verify-pi-128k.json
```

Use the stdout/stderr log of the current manual assembly server for `--server-log`. For example, start it with `bin/serve --low-ram > .local/local.log 2>&1`. Keep other requests off that server during the check. The verifier compares Pi and server token counts, checks all three requests asked for 8,192 output tokens, and checks file fallbacks stayed at zero.

Run the CPU budget check first after a Pi upgrade or window change. It sends the same document through the installed Pi client to a temporary local HTTP recorder. It checks the tokenized input length, reasoning level and wire output allowance. It takes a few seconds and does no model inference.

```sh
.venv/bin/python .agents/skills/verify-inkling/scripts/pi_budget.py --tokens 131072 --seed 31 --effort medium
```

Pi 1.7.0 estimates fresh input before the model reports usage. On this 131,072-token archive, both 139,264 and 163,840 estimate windows caused Pi to request only one output token. The dedicated profile uses 180,224, a 31-minute idle timeout and a 4,096-token compaction reserve. To reproduce the earlier failure offline, add `--window 139264` to the CPU check. A different document can have a different ratio of characters to Inkling tokens. [Pi output budget](https://github.com/earendil-works/pi/blob/main/packages/ai/src/api/simple-options.ts), [network settings](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/settings.md#network-and-retries).

To measure Pi and whole-service memory in one run, stop the manual listener you own and use the isolated trial. It launches one MLX server behind the original assembly HTTP binary, prepares a temporary Pi configuration for its port, and samples the Mac processes throughout the conversation. It checks the exact document, all three answers, full reply budgets, file-backed hits, no extra checkpoint write, normal pressure and at least 100 fresh input tokens/s. It releases its server and temp directory after collecting the counters. The trial creates a temporary Pi configuration using the normally registered Inkling provider.

```sh
PYTHONPATH="$PWD/.local/qualified-runtime" .venv/bin/python .agents/skills/verify-inkling/scripts/pi_trial.py \
  --tokens 4096 --effort medium --seed 11 --window 180224 --out .local/verify-pi-service-4k.json
```

`--window` is Pi’s estimate window. `--tokens` is the required server-tokenized document length. `--malloc-space-efficient 1` tests Apple's allocator in the server process while the Pi client retains its own policy.

Before changing `compaction.keepRecentTokens`, run `node .agents/skills/verify-inkling/scripts/pi_compaction.mjs`. This CPU check exercises the installed Pi cut-point and session reconstruction on exact 64K/128K native fixtures with one, six and twelve later turns. It reports whether the original document remains verbatim and Pi's estimated prompt size with a fixed summary. To qualify a new default, exercise a real compacted Pi chat, ask for unseen facts near the start, middle and end, and measure the next two requests' cache reuse, real input tokens, answer time and whole-service peak. A summary can omit an arbitrary original detail. Keep the source available when exact recall matters. [Pi compaction](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/compaction.md).

For a coding session, start the native server with `bin/serve --tools`, register the normal model and run `.venv/bin/python .agents/skills/verify-inkling/scripts/pi_shell_tools.py --out .local/verify-pi-shell.json`. It uses real Pi from a temporary client directory. Each of `read`, `ls`, `grep`, `find` and `bash` must execute successfully and return an unknown value that appears in the model's final answer. The launch command uses the ordinary Pi profile and permits the same five built-in tools as the README.

To verify contention on an idle native coding server, run `.venv/bin/python .agents/skills/verify-inkling/scripts/tools_overlap.py --out .local/verify-tools-overlap.json`. The streaming and non-streaming requests must both return the expected integers. The health response must show one request active and one waiting during the overlap, then both counts must reach zero. Run `.venv/bin/python llm.asm/00-engine/tests/test_tools_queue.py` for the CPU checks of arrival order, expiration, cancellation and overflow.
