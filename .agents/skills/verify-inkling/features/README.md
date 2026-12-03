# Verified API features

Use the [launch and doctor](../SKILL.md) from the checkout root with one inference workload on the GPU. The automatic drive owns its port and leaves its JSON after exit. The two manual drives use an idle local chat server with the default model loaded.

| Feature | Drive | Evidence |
|---|---|---|
| [Assembly HTTP](transport.md) | Standard and long builds under Rosetta | Real HTTP, SSE, cancellation and concurrency with the built-in mock backend |
| [Long context and RAM](long-context.md) | Fresh document plus a different question about it | Correct answers, GPU timers and simultaneous Mac service footprint |
| [Prompt cache edits](cache.md) | Retry, append, edit, switch branches | Correct visible answers and exact cache hit counts |
| [Reasoning](reasoning.md) | Fixed questions at medium and high, Pi chat and five native Pi coding tools | Exact answers, finish reasons and correct results from real tool calls |

The native endpoint supports both document chat and Pi tools. The [same-session check](reasoning.md#native-pi-document-and-tools) verifies both together. Use the assembly transport for the historical plain-chat baseline.
