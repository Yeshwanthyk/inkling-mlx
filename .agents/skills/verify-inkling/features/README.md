# Verified API features

Use the [launch and doctor](../SKILL.md) from the checkout root with one inference workload on the GPU. The automatic drive owns its port and leaves its JSON after exit. The two manual drives use an idle local chat server with the default model loaded.

| Feature | Drive | Evidence |
|---|---|---|
| [Assembly HTTP](transport.md) | Standard and long builds under Rosetta | Real HTTP, SSE, cancellation and concurrency with the built-in mock backend |
| [Long context and RAM](long-context.md) | Fresh document plus a different question about it | Correct answers, GPU timers and simultaneous Mac service footprint |
| [Prompt cache edits](cache.md) | Retry, append, edit, switch branches | Correct visible answers and exact cache hit counts |
| [Reasoning](reasoning.md) | Fixed questions at medium and high, Pi chat and a native Pi file read | Exact answers, finish reasons and a real tool response |

The API verifier covers batch-one plain-text chat. Pi tool execution uses a separate server mode.
