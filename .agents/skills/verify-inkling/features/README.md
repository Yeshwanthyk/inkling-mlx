# Verified API features

Use the [launch and doctor](../SKILL.md) from the checkout root with one inference workload on the GPU. The automatic drive owns its port and leaves its JSON after exit. The two manual drives use an idle local chat server with the default model loaded.

| Feature | Drive | Evidence |
|---|---|---|
| [Long context and RAM](long-context.md) | Fresh document plus a different question about it | Client result, GPU timers and Mac process samples |
| [Prompt cache edits](cache.md) | Retry, append, edit, switch branches | Correct visible answers and exact cache hit counts |
| [Reasoning](reasoning.md) | Fixed questions at medium and high | Exact visible answers and finish reasons |

The API verifier covers batch-one plain-text chat. Pi tool execution uses a separate server mode.
