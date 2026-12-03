"""Serve host MLX through the upstream Linux assembly server in a Lima Rosetta guest."""
import argparse
import shlex
import signal
import socket
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path

import mlx.core as mx

from adapter import model_family, serve

BINARY = Path(__file__).resolve().parents[1] / "http-server/build/asm-llm-server-long"
RELAY = b'#!/bin/sh\nexec socat STDIO UNIX-CONNECT:engine.sock\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-id", help="Stable public model name (default: model path)")
    parser.add_argument("--vm", default="llm-asm-mlx")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--prefill-step", type=int, default=512)
    parser.add_argument("--kv-bits", type=int, choices=(4, 8))
    parser.add_argument("--prefix-cache-mb", type=int, default=0, help="Single retained prefix, in decimal MB")
    parser.add_argument("--inkling-prefix-cache", dest="inkling_prefix_cache_mb", action="store_const", const=1024, default=0,
                        help="Retain exact Inkling prefixes within a 1024 MB budget")
    parser.add_argument("--inkling-prefix-cache-mb", type=int, dest="inkling_prefix_cache_mb",
                        help="Budget for reusable Inkling snapshots in decimal MB")
    parser.add_argument("--inkling-prefix-storage", choices=("memory", "temporary-file"), default="memory",
                        help="Store long Inkling checkpoints in RAM or in a private temporary file")
    parser.add_argument("--inkling-prefix-disk-mb", type=int, dest="inkling_prefix_disk_mb",
                        help="Separate budget for retained Inkling checkpoint files in decimal MB, "
                             "so --inkling-prefix-cache-mb bounds only resident state")
    parser.add_argument("--inkling-idle-seconds", type=int, dest="inkling_idle_seconds",
                        help="Free Inkling weights after this many quiet seconds and reload on the next request")
    parser.add_argument("--max-thinking-tokens", type=int, help="Inkling reasoning budget before the final answer")
    parser.add_argument("--mlx-cache-mb", type=int, help="Limit MLX reusable allocation buffers (decimal MB)")
    parser.add_argument("--mlx-memory-mb", type=int, help="MLX scheduling guideline in decimal MB")
    args = parser.parse_args()
    if args.mlx_memory_mb is not None:
        if args.mlx_memory_mb <= 0:
            parser.error("MLX memory guideline must be positive")
        mx.set_memory_limit(args.mlx_memory_mb * 1_000_000)
    if args.mlx_cache_mb is not None:
        if args.mlx_cache_mb < 0:
            parser.error("MLX buffer cache budget must be nonnegative")
        mx.set_cache_limit(args.mlx_cache_mb * 1_000_000)
    family = model_family(args.model)
    if family == "inkling" and (args.kv_bits or args.prefix_cache_mb):
        parser.error("--kv-bits and --prefix-cache-mb apply to Qwen models")
    if family != "inkling" and (args.inkling_prefix_cache_mb or args.max_thinking_tokens is not None
                                or args.inkling_prefix_storage != "memory" or args.inkling_prefix_disk_mb):
        parser.error("--inkling-prefix-cache and --max-thinking-tokens require an Inkling model")
    if args.inkling_prefix_disk_mb is not None:
        if args.inkling_prefix_disk_mb <= 0:
            parser.error("Inkling checkpoint file budget must be positive")
        if not args.inkling_prefix_cache_mb:
            parser.error("--inkling-prefix-disk-mb requires a positive --inkling-prefix-cache-mb")
        if args.inkling_prefix_storage != "temporary-file":
            parser.error("--inkling-prefix-disk-mb requires --inkling-prefix-storage temporary-file")
    if args.inkling_idle_seconds is not None and args.inkling_idle_seconds < 0:
        parser.error("idle unload seconds must be nonnegative")
    if family != "inkling" and args.inkling_idle_seconds is not None:
        parser.error("--inkling-idle-seconds requires an Inkling model")
    if args.max_thinking_tokens is not None and args.max_thinking_tokens < 0:
        parser.error("thinking budget must be nonnegative")
    if not (0 <= args.port <= 65535 and args.prefill_step > 0 and args.prefix_cache_mb >= 0 and args.inkling_prefix_cache_mb >= 0):
        parser.error("invalid port, prefill size or prefix cache budget")
    if not BINARY.is_file():
        parser.error(f"Build {BINARY} first")
    port = args.port
    if port == 0:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
    info = subprocess.check_output(
        ["limactl", "list", "--format", "{{.Status}} {{.Dir}}", args.vm], text=True).strip()
    if not info:
        parser.error(f"Create the Lima guest {args.vm!r} as described in README.md")
    status, cfg = info.split(" ", 1)
    if status == "Stopped":
        subprocess.run(["limactl", "start", "--tty=false", args.vm], check=True)
    elif status != "Running":
        parser.error(f"Lima guest {args.vm!r} is {status}")
    ssh = ["ssh", "-T", "-S", "none", "-F", str(Path(cfg) / "ssh.config"),
           "-o", "ExitOnForwardFailure=yes"]
    guest = "lima-" + args.vm
    temp = subprocess.check_output([*ssh, guest, "mktemp -d /tmp/llm-mlx.XXXXXXXX"], text=True).strip()
    with ExitStack() as cleanup:
        cleanup.callback(subprocess.run, [*ssh, guest, "rm -rf -- " + shlex.quote(temp)])
        setup = "cd " + shlex.quote(temp) + " && command -v socat >/dev/null && "
        with BINARY.open("rb") as binary:
            subprocess.run([*ssh, guest, setup + "cat > server && chmod 700 server"], stdin=binary, check=True)
        subprocess.run([*ssh, guest, setup + "cat > relay && chmod 700 relay"], input=RELAY, check=True)
        # A single private SSH channel carries the original binary engine frames.
        # Keep stdin explicitly open for the background listener in a noninteractive shell.
        script = (setup + "{ exec 8<&0; socat STDIO UNIX-LISTEN:engine.sock <&8 & bridge=$!; "
                  "while [ ! -S engine.sock ]; do kill -0 $bridge || exit 1; sleep 0.01; done; "
                  + shlex.join(["./server", "--engine", "./relay", "--model", args.model_id or args.model, "--template",
                                "inkling" if family == "inkling" else "qwen3",
                                "--host", "127.0.0.1", "--port", str(port)]) +
                  '; rc=$?; kill "$bridge" 2>/dev/null; wait "$bridge" 2>/dev/null; exit "$rc"; }')
        host_sock, ssh_sock = socket.socketpair()
        with host_sock, ssh_sock:
            proc = subprocess.Popen([*ssh, "-L", f"127.0.0.1:{port}:127.0.0.1:{port}", guest, script],
                                    stdin=ssh_sock, stdout=ssh_sock)
            ssh_sock.close()
            try:
                with host_sock.makefile("rb") as source, host_sock.makefile("wb") as sink:
                    serve(source, sink, args.model, args.prefill_step, args.kv_bits, args.prefix_cache_mb,
                          args.inkling_prefix_cache_mb, args.max_thinking_tokens, args.inkling_prefix_storage,
                          args.inkling_idle_seconds, args.inkling_prefix_disk_mb)
            finally:
                host_sock.close()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    proc.wait()
            if proc.returncode:
                sys.exit(proc.returncode)


if __name__ == "__main__":
    def shutdown(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, shutdown)
    try:
        main()
    except KeyboardInterrupt:
        pass
