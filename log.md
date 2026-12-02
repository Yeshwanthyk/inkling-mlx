# Experiment log

Dates are local to the test Mac. Token rates use batch size one. Memory values are decimal GB. Server timings start on the HTTP client after the model is resident. First visible text can arrive later than the first internal model token.

## 2026-12-02 to 2026-12-03 · Integration and baseline

1. Checked the upstream engine architecture and other users’ M4 Pro results. Started with small Qwen models to prove the Mac GPU path and isolate transport overhead. The 0.8B model passed a 262,016-token direct recall trial. The Qwen 4B model served 65,536-token inputs. The 35B download was paused when Inkling became the primary target. Those Qwen results are separate from Inkling.
2. Reused the upstream NASM server, its binary engine ABI, streaming client and CPU regression suite. Added a larger-body build for long requests and a macOS MLX peer. The upstream Qwen chat check returned Paris and Tokyo and reported a cache hit. Two DeepSeek V4.1 Flash workers provided the initial benchmark and recall fixture. Integrated the two and fixed offset accounting and visible-answer scoring.
3. Added Inkling text chat rendering and a backend using the pinned runtime’s packed decoder. All 39 tokenizer comparisons matched byte-for-byte. The original server test passed 25 sequential and 96 mixed concurrent completions including cancellation, UTF-8 and stop handling.
4. On the flash-split weights, increasing the expert cache from 256 to 1,024 MB on one 512-token prompt cut reads submitted from 44.21 to 26.52 GB. Decode increased from 4.91 to 6.50 tok/s. Process footprint rose from 6.20 to 7.24 GB. Both returned the same correct visible answer.
5. At 4,096 input tokens, increasing prefill chunk size from 256 to 1,024 reduced time to first model token from 89.95 to 57.06 seconds. Process peak rose from 9.23 to 14.30 GB. One matched native trial per configuration. Both passed strict recall.
6. Through the assembly endpoint, the flash model returned all three passkeys. A 4,096-token fresh request took 59.80 seconds to visible content. An identical replay reused 4,095 tokens and took 5.51 seconds. Both answers matched. The reasoning budget was 16 tokens.
7. Stopped an uncapped-buffer 16K run after macOS reported critical memory pressure at 18.47 GB server process peak. Retried with 256-token prefill, 256 MB expert cache, 128 MB reusable MLX buffers, Q4 global KV and a retained prefix. The 16,384-token seed-21 request passed strict recall in **357.87 s to visible text**. A genuine follow-up about a name buried in the input passed in **8.11 s**, reusing 16,383 tokens.
8. Added byte-bounded exact-token checkpoints for retries, tail edits and appended conversations, together with a real HTTP cache regression. Prepared an all-resident 5.4 GB quantization of Inkling to remove per-request flash expert reads. At this checkpoint, the fresh-latency target and new cache cases await qualification.
9. Created the personal repository, pinned both weight sets and the runtime, prepared a stable loopback URL and Pi provider registration. Follow-up runs and known failures are recorded below.

## Packed checkpoint on 2026-12-03

On the same Mac and pinned runtime, switched the flash-split quantization to the 5.38 GB resident quantization. The API, Q4 global KV, prefill step 256, sampler, 16-token reasoning cap and seeds stayed fixed. The cache service also gained byte-bounded document anchors. A cold row means zero prompt-cache hits in an already loaded server. Both 16K workloads beat the 71.57 s visible-latency target. The two-seed median went from 361.21 to 53.17 s, down 85.3%. The model card reports quality differences from the original weights. Recall here measures three ordered passkeys and a separate named fact in the middle of the input.

| Fresh input | Seed | First visible, s | Input tok/s during prefill | Model output tok/s | Peak MLX, GB | Follow-up, s | Tokens reused |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 11 | 11.92 | 362 | 26.45 | 8.346 | — | — |
| 16,384 | 21 | 49.42 | 337 | 24.78 | 8.526 | 3.67 | 16,383 |
| 16,384 | 31 | 56.91 | 291 | 24.67 | 8.353 | 1.38 | 16,383 |
| 32,768 | 31 | 117.83 | 280 | 21.20 | 8.618 | 2.76 | 32,512 |
| 65,536 | 41 | 278.10 | 237 | 20.95 | 8.935 | 3.10 | 65,280 |

All five fresh prompts and all four follow-ups passed. The flash control used 5.177 and 5.544 GB peak MLX on the 16K seeds. The packed profile spends more RAM to avoid on-demand expert reads. The six HTTP cache cases passed, including an opening fact edit and a return to the previous document. Pi through the local plain-chat endpoint answered Tokyo. See [request data](results/), [packed runtime counters](results/packed-runtime.jsonl), [flash runtime counters](results/flash-runtime.jsonl), and [cache results](results/cache-contract.jsonl).

Removed the completed Qwen 0.8B and 4B downloads, the partial Qwen 35B download and the superseded Inkling flash-split weights after checking for open files. Their allocated size totaled 26.63 GB. The active resident Inkling weights occupy 5.38 GB on disk. Both Inkling revisions remain pinned in the README.

The next acceptance criteria are at least 100 fresh input tokens/s at 65,536 tokens, smaller macOS process footprint, correct first and follow-up answers, and no further reduction in weight or KV precision or reasoning budget. Retained memory, transient Metal allocations and macOS physical footprint are distinct metrics. The target supersedes the earlier sub-20-second cold latency request.
