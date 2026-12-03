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

## 2026-12-03 · Reasoning and RAM qualification

The 16-token reasoning cap passed recall but answered only one of five arithmetic, logic, code and instruction cases. An unrestricted effort-zero run passed all five. Added genuine high (the official template default) and medium reasoning to the assembly endpoint, with all seven named effort strings checked in the upstream CPU suite. High at 16K returned all three passkeys in 65.16 s to visible text, with the named follow-up in 4.72 s. At 64K it processed 65,536 fresh input tokens in 261.41 s (251 tok/s) and then exhausted the old 2,048-token output limit entirely inside reasoning. The empty first answer failed. That run used 9.253 GB sampled peak process footprint. The first idle sample overlapped startup.

The 16-token cap was removed from the launcher. The long assembly build now permits an 8,192-token response. The MLX adapter uses the native reasoning closer near the end of a caller's budget to leave up to 64 tokens of final-answer space. A user-specified lower cap is still available. Pi now advertises High and Medium, a 65,536-token total context and up to 8,192 output tokens. A clean install and migration both preserve other providers.

Two OpenCode Go DeepSeek V4.1 Flash writers built an aligned snapshot policy and a Mac process sampler. Integration retires superseded snapshots when the same branch advances and checks correctness following retries, edits and router changes. The sampler takes a real physical-footprint reading every 0.2 s, compares macOS pressure levels and keeps the client's result. Per-request MLX peaks are separate. The verification skill starts and stops an owned server and checks the end-to-end speed, correctness and memory results. The RAM trials use one resident model and serialized requests.

### Throughput headroom on this Mac

Six warmed 4,096-square FP16 GEMMs had median 6.00 TFLOP/s. Six single-operation passes reading and writing a 128 MiB FP16 array had median effective bandwidth of 197.1 GB/s. The earlier 109.3 GB/s row used a two-operation expression and is historical. [Raw samples](results/metal-ceiling-single-op.json).

A rough 64K prefill model uses two operations per active parameter (about 10.8 billion operations/input token), plus attention over eight global and forty sliding visits (about 3.72 billion more, averaged over a fresh 65,536-token sequence). At the measured large-GEMM rate this corresponds to roughly 413 input tokens/s. Routing, packed-weight unpacking, nonlinear layers and kernel scheduling make this an arithmetic reference only. The real high-effort control produced 251 input tok/s. Decreasing temporary buffers can spend some of that headroom while preserving the 100 tok/s floor.

The original model card also measures the quality cost of the 5.38 GB checkpoint. On the author's unconstrained-closure comparison with effort zero, the original versus packed scores were 94.0% versus 92.5% on the 200-example GSM8K subset and 89.6% versus 76.8% on strict HumanEval. Our release gates compare this same packed checkpoint across memory settings. [Pinned model card](https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-5.4GB/blob/d470c9c15fdccf7380c401c7fd72e291d92c6b0d/README.md).

### Smaller prefill chunks at 16K

Each row used 16,384 fresh input tokens, high reasoning, seed 21, a 2,048-token output budget, Q4 global KV and the same 5.38 GB weights. The process was restarted and warmed with an unrelated short chat before each trial. All five retrieved three passkeys and a different fact in the follow-up under normal Mac memory pressure.

| Chunk | MLX allocator cap, MB | Peak process, GB | End process, GB | Fresh input tok/s | First visible, s | Follow-up visible, s |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 128 | 8.167 | 6.393 | 335.3 | 133.25 | 5.37 |
| 128 | 128 | 7.943 | 6.393 | 284.6 | 71.30 | 5.04 |
| 64 | 128 | 7.672 | 6.381 | 214.9 | 93.34 | 4.86 |
| 64 | 32 | 7.852 | 6.292 | 205.7 | 96.82 | 4.88 |
| 32 | 128 | 7.925 | 6.393 | 119.2 | 147.52 | 5.43 |

At the same allocator limit, chunk 64 used 495 MB less peak process memory than chunk 256 on this seed. Lowering the allocator limit further reduced end-of-request memory by 89 MB but raised the measured peak by 180 MB. Kept 128 MB for the context sweep. The different chunk sizes generated different amounts of private reasoning even at temperature zero. The 256-token run reached the answer reserve. Each row is a single observation. [256](results/anchor256-high-16384-s21.json), [128](results/anchor128-high-16384-s21.json), [64](results/anchor64-high-16384-s21.json), [smaller allocator](results/allocator32-high-16384-s21.json), [32](results/chunk32-high-16384-s21.json).

At 65,536 fresh tokens with chunk 64, high reasoning read 170.1 input tok/s. It returned all three passkeys in 481.43 s to first visible text and the name in 8.57 s on the follow-up, with 65,472 tokens reused. The run reached the response reserve, decoded at 20.45 tok/s, peaked at 9.292 GB physical footprint and reached warning system pressure. That sampler recorded the worst level only. Later runs count samples at each level. It failed the normal-pressure gate. MLX peak increased from 8.000 GB on the fresh request to 8.812 GB on the follow-up. The retained checkpoint was about 818 MB, and the follow-up advanced its boundary by only 64 tokens. [Request data](results/lean-high-65536-s41.json).

The host MLX adapter still rejected output budgets over 2,048 even after enlarging the assembly build. Aligned the adapter limit with the 8,192-token long build. The binary-frame boundary check accepted 2,048, 2,049 and 8,192 and rejected 0 and 8,193. Increased Pi’s advertised total context to 73,728 so a 65,536-token input leaves 8,192 tokens for the answer. `pi --list-models inkling` showed the new window and thinking support.

### Checkpoint placement and reuse

At 64K, a 32-token chunk read 97.0 fresh tokens/s, below the 100 target, and used 9.266 GB peak. The savings over chunk 64 on the same document were 26 MB. Both answers were correct. Kept 64-token chunks. On a second 64K document, medium with chunk 64 passed at 179.9 input tok/s and 20.60 generated tok/s. First visible text took 377.53 s and the follow-up took 5.95 s with 65,472 tokens reused. The peak was 9.154 GB under normal pressure. [32-token high run](results/chunk32-high-65536-s41.json), [64-token medium run](results/qualified-medium-65536-s31.json).

Two changes were screened independently on the original 16K high seed-21 document, holding the packed weights, global KV and 64-token chunk constant.

| Treatment | Peak process GB | End process GB | Input tok/s | Peak MLX on follow-up GB |
|---|---:|---:|---:|---:|
| RAM checkpoint advancing every chunk | 7.672 | 6.381 | 214.9 | 7.415 |
| Keep the current checkpoint for advances under 512 tokens | 7.596 | 6.391 | 216.5 | 7.106 |
| Write exact checkpoints to private scratch files | 7.472 | 6.020 | 213.4 | 6.740 |

All three runs returned the same passkeys and follow-up answer under normal pressure. They also generated the same 410 reasoning tokens on the first turn and 96 on the second. Delaying the advance avoided creating a new checkpoint at 16,384 when the existing 16,320-token prefix still matched. The file-only prototype wrote two 364,563,395-byte snapshots at 0.245 s and 0.159 s; combining the changes avoids the second write on this follow-up. The file contains the existing tensor bytes. It is anonymous on macOS and closes on eviction or process exit. MLX state and the whole Mac process are measured separately. [RAM](results/anchor64-high-16384-s21.json), [delayed advance](results/stride-high-16384-s21.json), [file storage](results/scratch-high-16384-s21.json).

Added a native-state round trip on MLX’s CPU stream for packed KV bytes, scales, sliding KV, convolution buffers, sequence offsets, router and L18 state. Two independent restores stayed identical to the stored data after mutating the first restore. The temporary file had zero directory links and a simulated full volume preserved a working RAM checkpoint.

### 64K with exact file-backed checkpoints

Both efforts passed on 65,536 fresh input tokens with 64-token chunks, a 128 MB MLX allocator limit, a 2,048-token response budget and the 1 GiB HTTP guest. The two seeds differ between efforts and match their respective RAM controls. Each treatment used one fresh document plus a genuine follow-up that asks for a different fact.

| Effort / seed | Peak process GB, RAM → file | End process GB, RAM → file | Fresh input tok/s | Generated tok/s | First visible s | Follow-up visible s |
|---|---:|---:|---:|---:|---:|---:|
| High / 41 | 9.292 → 8.259 | 6.887 → 6.058 | 179.4 | 20.37 | 462.07 | 8.68 |
| Medium / 31 | 9.154 → 8.268 | 6.885 → 6.060 | 177.4 | 20.55 | 382.75 | 6.03 |

Both follow-ups skipped 65,472 input tokens. A single 817,548,259-byte unlinked scratch file served each conversation. Neither run fell back to RAM. The number of private reasoning tokens matched the RAM control on both first turns and follow-ups. All 2,294 high and 1,885 medium process samples reported normal system pressure. Peak footprint fell 11.1% at high and 9.7% at medium. [High](results/final-high-65536-s41.json), [medium](results/final-medium-65536-s31.json).

Replaying the original high-effort document after its follow-up with Pi’s full 8,192-token response allowance still hit the original 65,472-token prefix. It returned the correct passkeys, used 8,105 thinking tokens and reached the answer reserve. First visible text took 402.99 s even on the cache hit. Decode was 20.16 tok/s. The replay peaked at 7.732 GB and made zero further checkpoint writes. Medium on its distinct 64K document used 265 thinking tokens and stopped naturally. Two real Pi invocations sent the requested medium/high wire values, model ID and 8,192 response budget to an isolated local request recorder. [Pi request options](results/pi-wire-options.json).

The complete 1 GiB-guest service peaked at 9.273 GB during the medium trial. The simultaneous charges were 8.263 GB for MLX, 0.899 GB for the VM, 0.108 GB for Lima and 0.003 GB for SSH. Its end-of-request service footprint was 7.071 GB. The high service sampler started during the fresh request, so its 9.251 GB observed peak covers only part of the trial. These are Mac process charges, excluding the benchmark client. System-wide pressure includes other applications and reclaimable file-cache pages. [Complete medium observation](results/service-medium.json), [partial high observation](results/service-high-partial.json).

### Allocator and assembly guest

Combining the delayed checkpoint advance and temporary-file storage at 16,384 tokens gave 7.484 GB peak and 6.015 GB after the follow-up with a 128 MB MLX allocator cache. With reusable allocator buffers disabled, the same high-effort document used 7.427 GB peak and 5.896 GB after the follow-up. Fresh input was 213.8 and 213.5 tok/s respectively. First visible text took 93.64 and 93.72 s. Both requests and their follow-ups returned the expected answers under normal pressure. The smaller cache became the default for the 64K trials. [128 MB](results/final-a128-high-16384-s21.json), [zero](results/final-a0-high-16384-s21.json).

Rosetta faulted in the original large ELF zero-initialized segment. On a small model-list request in the guest, releasing untouched pages at entry reduced the long server’s resident set from 345,899,008 to 6,852,608 bytes. That prototype still needed 512 MiB of guest memory to pass both server suites. Moving the client slots, raw token span and worst-case escaped response buffer to an anonymous mapping removed the large initial ELF segment. The standard and long executables each completed 25 sequential and 96 concurrent requests across 16 clients in 384 MiB. Both also passed at 512 MiB. 128, 192 and 256 MiB failed at least one suite. The mapping preserves buffer capacities and the HTTP/engine protocol. Guest RSS, configured guest RAM and total Mac service footprint measure different things. [RSS comparison](results/assembly-guest-memory.json), [guest sizes](results/assembly-mmap-guest-sizes.json), [384 MiB suite](results/assembly-mmap-384mib-suite.log).

Verified all 63 files in the pinned 5.38 GB checkpoint against the Hugging Face revision. The native tool server served its model list after 5.84 s and returned the first short arithmetic answer 7.41 s after process launch. Pi used its real file-read tool and recovered a newly generated marker. Both launch timings assume the local weights and runtime are installed. [Weight verification](results/weight-verification.json), [readiness](results/service-readiness.jsonl), [Pi read](results/pi-read-tool.json).

With the 384 MiB guest and allocator cache disabled, the first qualified pair used 8.642 GB (high) and 8.671 GB (medium) at the whole-service peak. Fresh input rates were 176.1 and 175.8 tok/s. The medium whole-service measurement on the same seed fell 0.602 GB from the 1 GiB guest with the 128 MB allocator cache. Compiled both executables independently and obtained byte-identical binaries. During the real medium 64K prompt, Linux reported 7,618,560 bytes resident for the translated assembly process. [High](results/pinned-high-65536-s41.json), [medium](results/pinned-medium-65536-s31.json), [guest RSS](results/assembly-pinned-footprint.json).

### Release on the 384 MiB guest

These batch-one runs used the 24 GiB M4 Pro, 64-token prefill chunks, an MLX allocator cache of zero, the 384 MiB assembly guest and one exact file-backed checkpoint. Each document starts with zero cached tokens. The follow-up asks a different question about the same document. The output allowance for the table is 2,048 tokens.

| Fresh input / effort | Input tok/s | Generated tok/s | First visible | Follow-up visible | Peak model process | Peak whole service |
|---|---:|---:|---:|---:|---:|---:|
| [16K / high](results/direct-control-high-16384-s21.json) | 209.0 | 24.5 | 95.3 s | 4.8 s | 7.41 GB | 7.93 GB |
| [64K / medium](results/pinned-medium-65536-s31.json) | 175.8 | 20.5 | 385.9 s | 6.0 s | 8.22 GB | 8.67 GB |
| [64K / high](results/pinned-high-65536-s41.json) | 176.1 | 20.5 | 468.4 s | 8.6 s | 8.24 GB | 8.64 GB |

At 64K, both efforts reused 65,472 tokens and answered both questions correctly. One private 0.818 GB scratch file retained the prefix with its original tensor bytes. The model process settled to 5.933 GB at high and 5.928 GB at medium after the 64K follow-ups. The complete running service measured 6.52 GB after the short verification chats. With local weights installed and the guest running, a fresh server process returned the first short arithmetic answer in 6.05 s. First-visible latency on a fresh 64K document also includes several minutes reading the document and generating its reasoning. [Idle footprint](results/service-idle.json), [startup](results/service-readiness.jsonl).

Compared with the matched RAM checkpoint, the pinned 64K high peak fell from 9.292 to 8.236 GB (11.4%). Medium fell from 9.154 to 8.221 GB (10.2%). The earlier medium whole-service capture was 9.273 GB with the 1 GiB guest and a 128 MB allocator cache. The selected medium setup used 8.671 GB at peak. The samples include MLX, Lima, its VM and the SSH relay and exclude the benchmark client. Every release run recorded normal system memory pressure.

The full-budget medium replay hit 65,472 tokens after the different follow-up, returned all three passkeys, generated 265 reasoning tokens and took 13.87 s to first visible text. The earlier full-budget high replay took 402.99 s with 8,105 reasoning tokens. The cache skips prefill for retained tokens. The requested reasoning budget still affects decode time.

Screened a synchronous safetensors write directly from the paused decoder. Native copies can duplicate its tensors during serialization. At 16K the matched control peaked at 7.409 GB and the direct write at 7.438 GB. At 64K medium, 8.221 GB became 8.150 GB. Kept the existing writer. The 71 MB medium process difference was below the 100 MB screen, and the whole service went from 8.671 to 8.677 GB. The MLX peak was identical in both cases. Skipped a second high-effort 64K trial of this candidate. The tested source remains at `c4b89c7`. [16K control](results/direct-control-high-16384-s21.json), [16K direct](results/direct-save-high-16384-s21.json), [64K direct](results/direct-save-medium-65536-s31.json).

Five general questions per effort passed with Pi’s full 8,192-token output allowance. The six real HTTP cache cases passed, including a changed opening fact, a new turn, the identical retry and a return to an earlier document. Identical retries matched both visible text and total completion count. Real Pi plain chat returned Tokyo. The same installation also passed a real file read in native tool mode. The verification skill now runs serial sweeps with resumable result files, records simultaneous service memory, tests a full-budget retry and exercises both original assembly builds. [Cache cases](results/cache-qualified.jsonl), [medium answers](results/quality-qualified-medium.json), [high answers](results/quality-qualified-high.json), [Pi chat](results/pi-qualified-chat.txt), [Pi tool](results/pi-read-tool.json), [assembly transport](results/assembly-release-suite.log).

### Prefill temporary tensors on the M4 Pro

The pinned runtime expands attention projections for twelve physical layers to FP16 and reuses them on three loop passes. It also holds a Python list of the preceding chunk’s decoder tensors after synchronous evaluation. We screened the two lifetimes separately, then together. The projection experiment expands the same packed weights per pass and still supplies an FP16 weight to the same Metal matrix multiplication. Setting the weight-cache boolean to false also changes the kernel on 16–32-token tails, so we excluded that shortcut from promotion. The probe ran in isolated server processes. [Upstream model](https://github.com/ShinMegamiBoson/lookatmyquant/blob/2021877957890c2e7059b8a524a8b3b3d74d0821/runtime_mlx/inkling/model.py), [Metal dispatch](https://github.com/ShinMegamiBoson/lookatmyquant/blob/2021877957890c2e7059b8a524a8b3b3d74d0821/runtime_mlx/inkling/fast_kernels.py), [prefill](https://github.com/ShinMegamiBoson/lookatmyquant/blob/2021877957890c2e7059b8a524a8b3b3d74d0821/runtime_mlx/inkling/generate.py), [experimental source diff](results/r2-prefill-experiment.patch).

Each 16K row is one fresh server, one exact 16,384-token high-effort document (seed 21, 2,048-token output budget), and a different follow-up question. Both answers and both reasoning-token counts matched across the four rows. The last two columns are sampled macOS physical footprints in decimal GB. The MLX column records the runtime allocator's high-water mark during the fresh request.

| Treatment | Fresh input tok/s | Fresh MLX GB | Model peak GB | Whole service peak GB |
|---|---:|---:|---:|---:|
| [Tagged runtime](results/r2-control-high-16384-s21.json) | 205.7 | 7.010 | 7.423 | 7.942 |
| [Release prior chunk references](results/r2-drop-high-16384-s21.json) | 214.4 | 6.776 | 7.212 | 7.735 |
| [Recompute FP16 projections](results/r2-exact-high-16384-s21.json) | 195.6 | 6.683 | 7.131 | 7.634 |
| [Both changes](results/r2-both-high-16384-s21.json) | 196.3 | 6.505 | 6.900 | 7.398 |

The combined treatment cut the observed whole-service peak by 544 MB (6.8%) at a 4.6% input-speed cost. The model settled to 5.897 GB after the requests, compared with 5.888 GB on the tagged runtime. The saving was during prefill. The upstream 384 MiB Lima/Rosetta guest carried the original assembly HTTP protocol for every row. Source research also ruled out running the unchanged ELF with stock Blink on macOS: the ELF needs epoll before accepting clients and Blink enables those syscalls only on supported hosts. We retained the tested guest. [Blink source](https://github.com/jart/blink/blob/f006a4fc6f/blink/syscall.c), [maintainer explanation](https://github.com/jart/blink/issues/73).

A separate run using only the public 6.2 GB MLX memory guideline gave 175.4 input tokens/s, 7.183 GB model peak, and 7.711 GB whole-service peak. Both answers were correct. We selected the two lifetime changes for the 64K comparison. [MLX guideline trial](results/r2-limit6200-high-16384-s21.json), [pinned MLX scheduler](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/scheduler.cpp).

### 64K with shorter-lived prefill tensors

One matched document per effort, same seeds and settings as the tagged release. Each first turn started with an empty prefix cache. First-visible time includes private reasoning.

| Effort | Whole service GB, stock → candidate | Model GB, stock → candidate | Input tok/s, stock → candidate | Generated tok/s | First visible s | Follow-up visible s |
|---|---:|---:|---:|---:|---:|---:|
| [Medium / 31](results/r2-both-medium-65536-s31.json) | 8.671 → 8.058 | 8.221 → 7.551 | 175.8 → 165.6 | 20.57 | 408.83 | 6.07 |
| [High / 41](results/r2-both-high-65536-s41.json) | 8.642 → 8.050 | 8.236 → 7.556 | 176.1 → 165.6 | 20.47 | 491.87 | 8.72 |

Both conversations kept a single 817,548,259-byte prefix file and reused 65,472 tokens on the follow-up. Fresh/follow-up reasoning counts were 265/97 for medium and 1,961/150 for high, the same as stock. Every system pressure sample was normal. Fresh MLX allocator peak fell from 7.775 GB to 7.075 GB at medium. The measured Mac process settled to 5.925–5.940 GB after the requests. This round traded approximately 6% of fresh throughput for about 0.6 GB of peak service memory.

The numerical verifier evaluated a full 64-token chunk followed by 13 short-tail shapes. Every one of the 200,058 final-token logits, all 248 state tensors and the decoder offsets matched the stock digests on this M4 Pro. As a negative control, switching off the projection cache unconditionally changed both logits and state at tails of 16, 17, 31 and 32 tokens. It had passed the long passkey test. This negative control is why a passing recall answer alone cannot qualify a kernel substitution. [Stock](results/r2-parity-stock.json), [same-kernel recompute](results/r2-parity-both.json), [changed kernel](results/r2-parity-dispatch-control.json).

### MLX memory guideline on the smaller working set

At 16K high, an independent run using a copied, patched runtime reproduced the 6.90 GB model peak. Setting the public MLX scheduler guideline to 6,200 decimal MB reduced the peak to 6.686 GB. Whole-service peak fell from 7.422 to 7.228 GB and input throughput was 202.3 versus 202.5 tok/s. Both answers and reasoning-token counts matched. The 64K medium comparison gave 8.058 versus 8.055 GB for the service, while input throughput fell from 165.6 to 150.7 tok/s. We kept the device default for long documents. The assembly launcher exposes the guideline as an opt-in flag for smaller contexts. [16K control](results/r2-overlay-high-16384-s21.json), [16K guideline](results/r2-overlay-limit-high-16384-s21.json), [64K guideline](results/r2-overlay-limit-medium-65536-s31.json).

### 98,304-token documents over assembly HTTP

The stock runtime passed the 96K medium case on seed 31, including exact passkeys, a different question about a middle record, and a full 8,192-output-token-budget replay. Input speed was 158.0 tok/s. The 2,048-budget fresh question took 637.65 s to first visible text; the follow-up took 7.29 s. Replay with the full output allowance took 16.33 s. Both subsequent requests hit 98,240 tokens. The one temporary file held 1,119,538,292 bytes; neither later request rewrote it. Peak for the service was 9.296 GB across the whole trial, including the replay. The model process alone peaked at 8.762 GB during the fresh/follow-up pair and settled to 5.948 GB. System pressure stayed normal. The launcher now allows 1,280 decimal MB of logical retained state, allocated on demand, so the file fits. Pi's published 73,728-token window remains the 64K input profile. [Stock 96K](results/r2-stock-medium-98304-s31.json).

With the two tensor lifetime changes and the default MLX scheduling guideline, the same 96K medium document used 8.694 GB whole-service peak and 8.183 GB model peak. That saves 602 MB (6.5%) across the service. Input speed was 151.6 versus 158.0 tok/s; decode was 18.68 tok/s on both runs. First visible text took 663.90 s, the different follow-up 7.37 s, and the 8,192-budget replay 16.37 s. Both later turns hit 98,240 tokens. All three answers and the 284/107/284 reasoning-token counts matched stock. This is one medium-effort 96K document and its two subsequent turns. [Candidate 96K](results/r2-overlay-medium-98304-s31.json).

On the candidate with the short-context 6,200 MB scheduling guideline, all six real assembly cache scenarios passed, as did five general questions at each of medium and high reasoning with an 8,192-token output allowance. Real Pi returned Paris both on that candidate and after restoring the stock runtime. The prepared assembly listener now advertises `inkling-mini` on loopback port 18080 with a 1,280 MB file-backed checkpoint budget. A fresh process returned its first arithmetic answer 6.70 s after launch with the Lima guest already up. After the Pi chat, the service used 6.453 GB, including 5.934 GB for the model process. Only the 5.4 GB checkpoint is in this project's models directory. [Cache edits](results/r2-overlay-cache.jsonl), [medium general answers](results/r2-overlay-answers-medium.json), [high general answers](results/r2-overlay-answers-high.json), [candidate Pi](results/r2-overlay-pi.txt), [live Pi](results/r2-live-pi.txt), [live idle](results/r2-live-idle.json), [startup](results/service-readiness.jsonl).

## December 3 — KV growth and checkpoint copies

The control uses the previously verified FP16 projection recompute and earlier release of the previous chunk. We tested each new change in its own process against the same 5.4 GB weights, Q4 global KV, 64-token chunks and 2,048-token response allowance. Peak service memory sums the model, VM, Lima and relay in the same sample.

Reserving the known Q4 prefill span matched all 200,058 final-token logits, the raw bytes of 248 decoder tensors, and state offsets at 15 lengths including 4,097 and 8,193. It did little for service memory. At 16K high the measured peak went from 7.409 to 7.466 GB. At 64K medium the control measured 8.058 GB and reservation measured 8.043 GB. Both 64K trials reached the same 7.075 GB MLX allocator peak. We retained ordinary KV growth. [Source diff](results/r3-global-reserve.patch), [growth parity](results/r3-growth-reserve.json), [16K control](results/r3-control-high-16384-s21.json), [16K reservation](results/r3-reserve-high-16384-s21.json), [64K reservation](results/r3-reserve-medium-65536-s31.json).

The allocation review also considered reserving across the editable boundary and first decode step. At the deployed 64-token prefill step, the 64K anchor is 65,472. Rounding that up to 256 already gives 65,536 rows, so the final prompt chunk fits the existing reservation. The first decode step beyond 65,536 can still cause growth. Reserving the whole 8,192-token answer would add up to 75.5 MB to all eight global Q4 slabs, including their serialized checkpoint. There is no measured gain for that policy. [Cache boundary](llm.asm/00-engine/runtime/mlx/inkling_cache.py), [measured reservation](results/r3-reserve-medium-65536-s31.json).

We repeated direct synchronous serialization of the live decoder, previously tested against the stock runtime. At 16K high it measured 7.420 GB versus 7.409 GB with a clone. At 64K medium the service used 7.907 GB versus 8.058 GB and both read 165.6 fresh tokens/s. The direct path reached its 6.918 GB MLX peak before writing the checkpoint and held that peak through the write. The control reached 7.075 GB. Both returned the same two answers, used 265 and 97 reasoning tokens, and reused 65,472 input tokens on the second turn. This comparison tests the extra clone once the other prefill allocations have been reduced. [16K direct](results/r3-direct-high-16384-s21.json), [64K direct](results/r3-direct-medium-65536-s31.json), [64K control](results/r2-both-medium-65536-s31.json), [allocator trace](results/r3-direct-64k-phases.jsonl).

The HTTP verifier now checks the number of tokens actually reused at both the decoder and the API. A warm result that reuses only boilerplate fails. Two deliberate bad cases (template-only reuse and disagreeing counts) failed the new check. Sixteen prior successful trials passed it. The project verifier also supports 131,072 input tokens and a 1,536 MB logical checkpoint budget.

We then changed the lifetime of GPU work during prefill. Dropping the preceding chunk’s unused return values changed the 16K high service peak by 1 MB. Waiting for evaluation after each four layer visits on chunks of at least 16 tokens lowered it from 7.409 to 7.144 GB with fresh input at 179.6 versus 201.9 tok/s. The same 15 numerical cases matched through 8,193 tokens. The change schedules the existing arithmetic and leaves single-token decode asynchronous. [Release trial](results/r3-release-high-16384-s21.json), [scheduling trial](results/r3-pace-high-16384-s21.json), [numerical check](results/r3-growth-pace.json), [source change](results/r3-pace.patch), [Apple MLX evaluation](https://ml-explore.github.io/mlx/build/html/usage/lazy_evaluation.html).

At 64K high on the second document, direct checkpoint writes reduced the peak again, from 8.050 to 7.872 GB. Fresh input ran at 169.5 tok/s, with 1,961 and 150 reasoning tokens and 65,472 tokens reused. We adopted direct file writes in the assembly adapter. The running serial decoder finishes saving before it advances. Each restored branch gets independent offsets and L18 state. The RAM fallback still clones if the temporary file fails. The cache regression checks both a pre-existing branch and a new restore after live tensor and metadata edits. [High direct](results/r3-direct-high-65536-s41.json), [high control](results/r2-both-high-65536-s41.json), [cache tests](llm.asm/00-engine/tests/test_inkling_cache_state.py).

At 64K medium with the original checkpoint writer, the layer scheduling change alone kept the same 7.075 GB MLX peak, while throughput fell to 152.9 tok/s. Since removing the checkpoint clone had separately lowered that peak, we screened the combination. [Scheduling alone at 64K](results/r3-pace-medium-65536-s31.json).

The combined profile passed both 64K documents. Measured against the original 384 MiB guest profile, the whole-service reduction was 12.8% at medium and 13.0% at high. Each row below is one fresh document and a different question about that document.

| Reasoning | Whole service GB, original → combined | Fresh input tok/s | Generated tok/s | Fresh visible s | Follow-up visible s | Reused tokens |
|---|---:|---:|---:|---:|---:|---:|
| [medium](results/r3-direct-pace-medium-65536-s31.json) | 8.671 → 7.564 | 153.1 | 20.59 | 441.19 | 6.18 | 65,472 |
| [high](results/r3-direct-pace-high-65536-s41.json) | 8.642 → 7.521 | 153.0 | 20.45 | 524.73 | 8.85 | 65,472 |

### 131,072 fresh tokens on assembly HTTP

At medium reasoning on seed 31, the 5.4 GB model read 128.1 fresh input tok/s and generated 17.56 tok/s. First visible text took 1,045.35 s (17m 25s) and correctly listed all three passkeys. A different question about the middle of the archive returned June Alvi in 7.40 s. Replaying the first question with an 8,192-token allowance returned the same passkeys in 23.10 s. Both subsequent turns reused 131,008 tokens. There was one 1,421,528,372-byte anonymous checkpoint, zero file fallbacks and no rewrites on follow-up or replay. The service reached 8.280 GB including the VM and relay. The model process peaked at 7.778 GB during the first two requests, and macOS memory pressure stayed normal on all three. This is one fresh 128K document at medium. [HTTP trial, replay and footprint](results/r3-direct-pace-medium-131072-s31.json).

The qualified assembly launcher's file-backed retention budget is 1,536 decimal MB. It is allocated on demand. The stock launcher retains its 1,280 MB budget. The low-RAM profile can be reconstructed by applying two recorded diffs to a copy of the locked wheel. A clean copy reproduced all four recorded runtime source hashes. [Reproduction](README.md#low-ram-runtime).

On the same combined profile, a fresh 16K high document used 7.097 GB for the service, versus 7.942 GB on stock. It read 179.9 fresh tok/s. A separate real 4,097-token numerical check used a 251,317,163-byte checkpoint. Uninterrupted prefill, the first checkpointed pass and a 4,032-token file hit gave identical final logits, all decoder-state tensors and offsets. [16K high](results/r3-direct-pace-high-16384-s21.json), [native file replay and numerical state](results/r3-qualified-checkpoint-parity.json).

On the prepared low-RAM assembly service, all six cache cases and all ten general answers passed (five medium and five high). With the guest already up, a fresh server process returned its first arithmetic answer in 6.55 s. The whole service used 6.590 GB immediately after the short verification chats. Pi high returned Paris. At 4,096 exact input tokens, a real Pi session retrieved the passkeys, returned the correct named fact on a resumed turn, and replayed the original response. Both later Pi turns reported 4,032 cached tokens. [Live configuration](results/r3-live-profile.json), [service footprint](results/r3-live-idle.json), [Pi conversation](results/r3-pi-medium-4096-s11.json).

### Pi output budget on a 128K document

Pi 1.7.0 initially sent all 131,072 tokens, then asked the server for only one generated token. The model spent 1,027.94 s reading that document and returned no visible answer. We stopped Pi during automatic recovery and preserved the failed report. Repeating the same client requests against a local recorder isolated Pi’s character-based input estimate. With an estimate window of 139,264 or 163,840 the fresh request allowed one output token. At 180,224 and 196,608 the client requested all 8,192 on the fresh, follow-up and replay requests. We selected the smaller passing window for the dedicated long-chat profile. The ordinary Pi profile stays at 73,728. [Failed live conversation](results/r3-pi-budget139264-medium-131072-s31.json), [request budgets and server counters](results/r3-pi-request-budgets.json), [Pi output budgeting](https://github.com/earendil-works/pi/blob/main/packages/ai/src/api/simple-options.ts).

On the corrected profile, a fresh Pi conversation at medium passed on the same seed. Pi sent 131,072 input tokens with zero cache hits. The server read 127.31 input tok/s and generated 17.60 tok/s. Pi returned all three passkeys in 1042.21 s. A resumed session answered a different question with June Alvi in 7.19 s. A separate replay returned the three original codes in 13.55 s. Both reused 131,008 tokens. All three live server counters recorded the full 8,192-token output allowance and zero checkpoint-file fallbacks.

The model process peaked at 7.773 GB during the Pi exercise. All 5,188 pressure samples were normal. The whole service measured 6.464 GB after that conversation. The separate 128K HTTP trial measured an 8.280 GB whole-service peak. The two samples use different scopes. A fresh copy of the pinned Python package plus both tracked patches reproduced all 63 deployed runtime files. The client preflight now catches the original one-token regression before running the model. [Pi conversation](results/r3-pi-medium-131072-s31.json), [process samples](results/r3-pi-medium-131072-s31-process.json), [post-conversation service memory](results/r3-live-after-128k.json), [HTTP measurement](results/r3-direct-pace-medium-131072-s31.json), [verification recipe](.agents/skills/verify-inkling/features/reasoning.md).

The documented offline Pi invocation also answered 14 + 13 with 27 at medium using its ordinary chat system prompt. The assembly listener stayed running on loopback.

## Further RAM measurements on the 128K Pi release

The baseline is `m4-pro-128k-pi-v3` on the same 24 GiB M4 Pro. The first screen keeps the 5.4 GB model, Q4 global KV, file checkpoints, 64-token prefill chunks, temperature zero and 2,048 output tokens. The 16,384-token high-reasoning document uses seed 21. A candidate advances on at least 0.10 GB less simultaneous whole-service peak, at least 100 fresh input tokens/s, and identical answers, reasoning-token counts and cache hits. An individual 16K run is a screen. Longer documents and repeated comparisons decide a release.

The runtime already waits after each four layer visits during prefill. We tested waiting after two visits to reduce the number of intermediate arrays alive together. The live control used 7.053 GB at 179.1 fresh input tok/s. Two visits used 6.972 GB at 161.3 tok/s. Both returned the same answers and used the same number of reasoning tokens. The 81 MB difference falls short of the promotion threshold. [Control](results/r4-pace4-high-16384-s21.json), [two visits](results/r4-pace2-high-16384-s21.json), [Apple MLX evaluation](https://ml-explore.github.io/mlx/build/html/usage/lazy_evaluation.html).

Waiting after each individual layer measured 6.965 GB at 139.2 fresh input tok/s. It saved another 6 MB over waiting every two visits. Neither change advanced. The pinned four-visit policy held the throughput advantage. [Every visit](results/r4-pace1-high-16384-s21.json), [two-visit patch](results/r4-pace2.patch), [one-visit patch](results/r4-pace1.patch).

Releasing the raw steering-weight dictionary after the packed layers had taken their weights used 6.980 GB versus 7.053 GB at 16K high. Fresh input ran at 179.6 versus 179.1 tok/s. The weights file holds 121.8 MB before conversion, and several arrays remain referenced by the layers. The measured 73 MB saving fell short of the 0.10 GB threshold, so the deployed runtime keeps the upstream attribute. [Measured trial](results/r4-steering-high-16384-s21.json), [experimental patch](results/r4-steering.patch).

A CPU-only tokenizer screen isolated the macOS heap policy. Three alternating launches per setting imported the deployed adapter and loaded the same model tokenizer, then encoded 16,385 tokens. Stock physical footprint after encoding ranged from 308.6 to 313.3 MB. With Apple's `MallocSpaceEfficient=1` it ranged from 104.9 to 108.3 MB. These figures cover the tokenizer process without model weights. The serving trial applies the option only to the model server and its subprocesses. [Measurements](results/r4-tokenizer-allocator.jsonl), [CPU measurement script](.agents/skills/verify-inkling/scripts/tokenizer_memory.py), [Apple libmalloc](https://github.com/apple-oss-distributions/libmalloc/blob/main/src/malloc.c).

The first whole-service allocator screen reached 6.936 GB at 16K high versus 7.053 GB on the interleaved experiment’s control. Both read 179.1 fresh input tok/s and returned identical visible answers and reasoning-token counts. This qualified the policy for repeated and longer trials. [16K allocator](results/r4-malloc1-high-16384-s21.json), [control](results/r4-pace4-high-16384-s21.json).

At 4,096 fresh tokens, five pairs alternated the order of stock and space-efficient model-server launches. Every session restarted the model, warmed it with a short request, then sent the same medium-effort document and a different follow-up. All ten runs passed recall, output matching, cache-hit, throughput and pressure checks. These are full HTTP conversations at batch one on AC power.

| Server heap | Runs | Whole-service peak GB, median (range) | Fresh input tok/s, median (range) |
|---|---:|---:|---:|
| [malloc-default](results/r4-malloc-default-rep1-medium-4096-s11.json) | 5 | 6.928 (6.898–6.943) | 186.8 (186.8–187.0) |
| [malloc1](results/r4-malloc1-rep1-medium-4096-s11.json) | 5 | 6.734 (6.730–6.758) | 186.6 (185.5–186.9) |

At 65,536 tokens and medium reasoning, the space-efficient server heap reduced whole-service peak from 7.564 to 7.286 GB. After the follow-up the service used 6.171 GB, down from 6.431 GB. Fresh prefill ran at 149.6 versus 153.1 tokens/s. Both runs returned the same two answers, generated the same number of tokens, and reused 65,472 tokens on the follow-up. This is one pair on seed 31. [New allocator](results/r4-malloc1-medium-65536-s31.json), [release control](results/r3-direct-pace-medium-65536-s31.json).

Packaged the qualified runtime as `bin/prepare-runtime`. A clean build and repeat verification run from a temporary destination exercised the pinned wheel, the two patches and the full runtime tree. The existing production link also verified. An integration check caught two cases in the first installer: an existing qualifying real directory and a copy missing an unpatched runtime module. The final command accepts the directory and rejects the incomplete copy. [Installer](bin/prepare-runtime), [checks](llm.asm/00-engine/tests/test_prepare_runtime.py).

At 64K and 128K, we ran Pi 1.7.0’s actual compaction cut-point and session-rebuilding code on the native archive, with a fixed summary and varying amounts of later chat. After one later turn, 8,192 and 20,000 recent-token settings both retained the full archive. After six later turns on the 128K case, the default 20,000 kept the archive verbatim (153,497 estimated tokens); 8,192 removed the archive (10,037 estimated tokens). After twelve turns both removed it. This measures message selection on CPU. Exact recall from a generated summary, active RAM and GPU speed after compaction remain separate live tests. The dedicated Pi settings keep the previous default. [Raw results](results/r4-pi-compaction-projection.json), [reproduction](.agents/skills/verify-inkling/scripts/pi_compaction.mjs).

The assembly engine serves one active model request across queued clients. The 64K and 128K decoder checkpoints used 817,548,259 and 1,421,528,372 bytes of private file storage on the measured fixtures. The pinned 1,536 MB shared retention budget can keep one of either size. Alternating distinct 64K archives can therefore lose their warm state. A disk-specific budget with an independent memory fallback limit would permit several saved documents without multiplying resident weights. [64K checkpoint](results/r4-malloc1-medium-65536-s31.json), [128K checkpoint](results/r3-direct-pace-medium-131072-s31.json), [queue](llm.asm/00-engine/runtime/http-server/request.inc), [retention and eviction](llm.asm/00-engine/runtime/mlx/inkling_cache.py).


### Exact storage for multiple Pi chats

Measured files use 817,548,259 bytes at 64K and 1,421,528,372 at 128K. Multiple Pi clients on one endpoint share the resident weights. A separate 4 GB SSD quota would accommodate four files of the measured 64K size or two of the 128K size. The current limit also permits RAM fallback. Keep a separate resident limit and exercise alternating unrelated chats before raising a default. The source review also identified a different bottleneck for a single active request. The 64K allocator peak comes during tail prefill, about 635 MB above the completed restore. [Research and source comparisons](results/multi-chat-cache-research.md).

At 64K high, the space-efficient server heap used 7.306 GB at peak against 7.521 GB in the matched control. Fresh input throughput measured 140.4 versus 153.0 tok/s. Output, reasoning-token counts and exact cache reuse matched for the fresh document and follow-up. This is one matched pair. The 15-shape Metal parity comparison and the saved-checkpoint replay also passed. [High trial](results/r4-malloc1-high-65536-s41.json), [control](results/r3-direct-pace-high-65536-s41.json), [tensor parity](results/r4-malloc1-parity.json).


### Pi setup from another directory or machine

Registered the ordinary provider and verified Pi without `--offline` from `/private/tmp`. The model returned 72 for 8 × 9. A clean clone in a path containing spaces installed the locked Python dependencies, prepared the qualified runtime, created both Pi profiles and built the long assembly executable. The fresh binary passed the server suite in the existing Alpine/Rosetta guest. Its Pi config returned 91 for 13 × 7 against the existing host. The 63 downloaded files passed the pinned Hugging Face verification. This reused the host’s model and existing guest. The cross-computer SSH recipe has not been tested on a second physical computer. [Setup evidence](results/r4-portable-setup.json), [portable instructions](README.md#set-up-an-apple-silicon-inference-host).

Switched the local endpoint to the native tool server. From a new client project Pi called `ls` for a random filename, `grep` for an unknown marker and `bash` for the byte count of a file. The three answers contained the values returned by their actual tools at medium reasoning. The tool server offers a 73,728-token total window. The 128K measurements belong to long-document assembly chat. [Shell-tool evidence](results/r4-pi-shell-tools.json).

The space-efficient heap trial on a real 131,072-token Pi chat answered all three questions correctly. Fresh prefill ran at 126.1 input tokens/s and the service peaked at 8.050 GB. The follow-up reused 131,008 tokens and answered in 7.51 seconds. macOS reported critical pressure in 11 samples and warning in 856. The experiment did not qualify for the default. [128K Pi trial](results/r4-malloc1-pi-medium-131072-s31.json).

The optional assembly idle timer released weights twice in a real 4K Pi chat. Whole-service footprint dropped from 6.240 to 0.714 GB and from 6.306 to 0.727 GB after five seconds of inactivity. The next question reused 4,032 tokens and answered in 9.03 seconds. All three answers passed. The normal-pressure gate failed on this run, so these are functional and latency observations. [Idle trial](results/r4-idle-verified-pi-medium-4096-s11.json).

A CPU replay using the original 1,536 MB cache policy and measured checkpoint sizes evicted A when B arrived for both 64K and 128K documents. Returning to A reported a miss. This supplies the legacy eviction control for the multi-chat test. [Legacy cache replay](results/r4-legacy-multichat-policy.json).

Verified the complete Pi coding command from a disposable project on the running endpoint. All five tools executed and returned their fixture’s actual value, including a nested file found by `find` and a release marker retrieved by `read`. Pi stayed available. The two-document 64K assembly experiment is deferred until the GPU can be dedicated to it. [Tool-call transcript](results/r4-pi-coding-tools.json).

### Public setup and checkpoint limits

Packaged the exact-checkpoint SSD and resident budgets as an opt-in assembly setting. CPU checks cover two independent files, eviction at either limit, unchanged accounting for the original single limit, and continued service after a request I/O failure. Review reproduced a legacy regression where 139,264 logical bytes fit a 100,000-byte limit. The corrected code retains only the newest 69,632-byte checkpoint in that case. A startup validation accidentally left an extra foreground server on port 8080. Stopping its worker released that listener while the Pi coding process stayed on 18080. The two-document 64K GPU trial remains deferred. [Cache tests](llm.asm/00-engine/tests/test_inkling_cache_state.py), [Pi trial](.agents/skills/verify-inkling/scripts/pi_switch.py).

Made the GitHub repository public and verified an anonymous HTTPS clone of the setup tag `m4-pro-128k-pi-v3.2` into a directory with spaces. From that clone a fresh virtual environment installed the lock, prepared the qualified runtime, created both Pi configurations and passed the cache, idle and installer suites. The newly built assembly executable passed its HTTP suite in the existing Rosetta guest. A fresh Pi coding client outside the checkout answered 13 × 7 through the live Mac. All 63 existing weight files matched the public, ungated model revision. This reused the current Mac, weights and guest. [Public clone verification](results/public-setup-v3.2.json).

### Share the native Pi coding endpoint

Reproduced HTTP 503 with the response `model is busy` on the live batch-one server while another Pi connection was active. The pinned native handler immediately rejected an overlapping request. Added a FIFO queue before model preparation with room for eight waiting requests and a five-minute admission timeout. Waiting clients share the resident model. The health route now reports active and waiting counts. The CPU HTTP suite checks ordering, cancellation, full queues and timeouts. Reloaded the coding endpoint at idle and observed one active and one waiting on the real Metal server. The streamed reply was 84, the overlapping normal reply was 21 and the final queue was empty. [Queue proof](results/pi-tools-overlap.json), [native transport tests](llm.asm/00-engine/tests/test_tools_queue.py).

### One Pi endpoint for documents and coding

Changed the default Mac launcher to serve the native Pi tool protocol on the qualified low-RAM runtime. It keeps one model resident, serializes requests, and stores exact checkpoints in private files. The default limits are 16 decimal MB of resident checkpoint payload, 4 GB of checkpoint files, and four entries. The original NASM HTTP server stays available through `bin/serve --low-ram` for benchmark comparisons.

Upgraded the stock Pi model registration from 73,728 to 180,224 total tokens. The normal provider works from any project and preserves existing settings, unrelated providers, customized provider entries and old sessions. The CPU wire test sent exactly 131,072 input tokens with the read tool and a full 8,192-token answer budget. Then a real 4,096-token Pi conversation recovered the three passkeys, called the read tool for an unknown marker, and retrieved a different document fact after the tool result. Both later turns reused 4,032 tokens. [Native 4K receipt](results/native-pi-tools-4096-s31.json).

The first combined 128K run read all 131,072 fresh tokens in 1,063.5 seconds (123.2 input tok/s), then consumed all 8,192 generated tokens. Pi ended with `length`. The server’s MLX allocation peak was 7.28 GB, and the model process reached 7.765 GB. macOS reported warning pressure in 2,438 of 7,802 samples. The run failed the functional check. Moved the existing assembly answer reservation into a common serial-generation entry point. An 8,192-token allowance now leaves up to 64 tokens for completing the answer on both native and assembly. The verifier records length-limited turns as failures and still exercises the independent tool and recall checks. [Failed native 128K run](results/native-pi-tools-131072-s31-length.json).

Built the upstream `00-engine/runtime/scheduler` native self-test from commit `cb3d23cc` and ran that static x86-64 ELF in the existing Rosetta guest. It passed page allocation, pinning, copy-on-write, rollback and exhaustion. These are upstream CPU cache behaviors. MLX performance remains a separate experiment. Stopped the idle assembly VM after the test and confirmed the native endpoint still served Pi. The explicit assembly launcher will start the guest when requested. [Scheduler receipt](results/upstream-scheduler-native.json).
