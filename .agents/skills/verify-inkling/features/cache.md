# Prompt cache edits

Repeated and appended turns reuse the correct document. An early fact edit changes the answer.

**Behaviors.** C1 repeats the original word, C2 appends a turn, C3 edits the final question, C4 changes the opening word and C5 returns to the first document.

**User entry point.** The real streamed chat endpoint and its `usage.prompt_tokens_details.cached_tokens` field.

**Drive.** Start a fresh manual server, then run the following command from the checkout root.

```sh
.venv/bin/python llm.asm/00-engine/tests/test_inkling_cache.py > .local/verify-cache.jsonl
```

**Proof.** All six rows must pass. An identical retry must reproduce the original visible answer and total completion token count, including private reasoning. The opening edit returns BIRCH with zero reused tokens. Returning to the earlier document returns MAPLE with a positive prefix hit.

**Gotchas.** A second run on a server that already cached this fixture invalidates the cold assertion. Restart the server you own. Pass `--prefill-step N` to this check when starting a server with a different chunk than the launcher default.
