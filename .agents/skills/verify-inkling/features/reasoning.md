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

For a coding-agent check, launch `bin/serve --tools` as the only server, then run `python3 .agents/skills/verify-inkling/scripts/pi_read.py --out .local/verify-pi-read.json`. The verifier creates a new marker in a temporary file and asks Pi to read it. A pass requires a real read-tool invocation, the marker in the tool response and the marker in the final answer. The temporary directory is removed after the drive.

For a long real Pi document, launch the assembly service and prepare the dedicated Pi configuration with `bin/install-pi-model --long-chat`. Run the command below with a fresh seed on a server that has not seen that document. It calibrates the installed Pi client's system-message overhead, streams the prompt over stdin and checks the exact input length and strict ordered recall on a fresh request and replay. A second Pi invocation resumes the same temporary session, asks about a different fact in the middle, and must report reuse of the document. The output records public answers, cached tokens and wall time through the CLI.

```sh
.venv/bin/python .agents/skills/verify-inkling/scripts/pi_context.py \
  --tokens 131072 --seed 31 --effort medium --out .local/verify-pi-128k.json
```

Pi 1.7.0 defaults to a five-minute HTTP idle timeout. The checkout's dedicated agent directory uses 31 minutes for long local prefills. It sets the automatic compaction reserve to 4,096 tokens. Pi’s default 16,384-token reserve would put its compaction threshold below 128K in this 139,264-token window. The ordinary Pi registration keeps its existing settings. Use the `pi_context.py` report to distinguish time for a fresh document from replay time. [Pi network settings](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/settings.md#network-and-retries).
