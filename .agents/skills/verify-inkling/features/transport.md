# Assembly HTTP on the Mac

The standard and long HTTP servers serve concurrent chat and recover after a client aborts.

**Behaviors.** T1 exercises request parsing, all chat templates, SSE, engine frames and cancellation. T2 runs mixed concurrent and sequential requests and checks open file descriptors after the clients leave.

**User entry points.** The original 00-engine HTTP routes running under Rosetta in the project's Lima guest.

**Drive.** Use the guest and linker from the [backend build instructions](../../../../llm.asm/00-engine/runtime/mlx/README.md). Build both executables. Install the guest's test tools once. Run on an idle guest between GPU comparisons.

```sh
make -C llm.asm/00-engine/runtime/http-server LD="${ELF_LD:-ld.lld}" all build/asm-llm-server-long
limactl shell --workdir /tmp llm-asm-mlx sudo apk add python3 binutils
.agents/skills/verify-inkling/scripts/guest_suite.sh > .local/verify-assembly.log
```

**Proof.** Each binary reports 25 sequential and 96 mixed concurrent completions through its built-in mock engine. Both suites must finish, check file descriptors, and reap their child processes. The driver removes its guest directory on exit. Use the [long-context drive](long-context.md) to exercise real Metal generation through the same HTTP frontend.

**Gotchas.** The two builds have different body and output limits. Guest RSS and macOS VM footprint measure different memory. Changing the guest size restarts its servers.
