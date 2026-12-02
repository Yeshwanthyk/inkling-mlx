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

**Proof.** Five expected values per effort, a normal stop for each answer, and Tokyo through Pi. The JSON contains the final visible answers. Keep model reasoning private.

**Gotchas.** The historical 16-token thinking cap changes answers. The server reserves at most 64 tokens near the end of the caller’s output budget for a visible answer. Identical answers on five examples only establish parity on those examples.
