"""Run the pinned native Pi tool server with bounded waiting for its single model.

The serial engine keeps exact Inkling checkpoints in private temporary files by
default, so a long coding conversation can reuse its prompt without multiplying
resident decoder state.
"""
from argparse import ArgumentParser
from collections import deque
from threading import Condition
from time import monotonic

from runtime_mlx import server as native

# Resident state is token ids, L18 arrays and short RAM snapshots. Decoder tensors
# of long prompts live in their own file budget, so 16 MB holds the metadata of
# several documents and 4000 MB holds two 128K checkpoints or four 64K ones.
PREFIX_CACHE_MB = 16
PREFIX_DISK_MB = 4000

upstream_handler = native.make_handler


class GenerationQueue:
    def __init__(self, capacity=8, timeout=300):
        self.capacity = capacity
        self.timeout = timeout
        self.condition = Condition()
        self.waiters = deque()
        self.active = False

    def status(self):
        with self.condition:
            return dict(active=int(self.active), waiting=len(self.waiters),
                        max_waiting=self.capacity, wait_timeout_s=self.timeout)

    def acquire(self, disconnected):
        with self.condition:
            if not self.active and not self.waiters:
                self.active = True
                return "ready"
            if len(self.waiters) >= self.capacity:
                return "full"
            ticket = object()
            self.waiters.append(ticket)
            deadline = monotonic() + self.timeout
            try:
                while True:
                    if disconnected():
                        return "disconnected"
                    remaining = deadline - monotonic()
                    if remaining <= 0:
                        return "timeout"
                    if not self.active and self.waiters[0] is ticket:
                        self.active = True
                        return "ready"
                    self.condition.wait(min(remaining, 0.25))
            finally:
                self.waiters.remove(ticket)
                self.condition.notify_all()

    def release(self):
        with self.condition:
            self.active = False
            self.condition.notify_all()


def add_cache_args(parser):
    parser.add_argument("--inkling-prefix-cache-mb", type=int, default=PREFIX_CACHE_MB,
                        help="Resident budget for exact Inkling checkpoints in decimal MB, "
                             f"0 disables them (default {PREFIX_CACHE_MB})")
    parser.add_argument("--inkling-prefix-storage", choices=("memory", "temporary-file"), default="temporary-file",
                        help="Store retained Inkling decoder state in RAM or a private temporary file")
    parser.add_argument("--inkling-prefix-disk-mb", type=int, default=PREFIX_DISK_MB,
                        help="Separate budget for retained checkpoint files in decimal MB, so "
                             "--inkling-prefix-cache-mb bounds only resident state "
                             f"(default {PREFIX_DISK_MB}; temporary-file storage only)")


def validate(args):
    if args.inkling_prefix_cache_mb < 0:
        raise SystemExit("Inkling prefix cache budget must be nonnegative")
    if not args.inkling_prefix_cache_mb:
        return
    if args.inkling_prefix_disk_mb is not None and args.inkling_prefix_disk_mb <= 0:
        raise SystemExit("Inkling checkpoint file budget must be positive")
    if args.device != "mlx":
        raise SystemExit("the exact Inkling prefix cache requires --device mlx")
    if args.drafter:
        raise SystemExit("--drafter speculation is not supported with the exact Inkling prefix cache; "
                         "pass --inkling-prefix-cache-mb 0 to keep the drafter")


def install_exact_cache(engine, args):
    """Give the serial engine the exact file-backed cache instead of its in-memory one."""
    budget = getattr(args, "inkling_prefix_cache_mb", 0)
    if not budget:
        return None
    if getattr(engine, "scheduler", None) is not None:
        native.log("note: exact Inkling prefix cache is off in batched mode")
        return None
    if getattr(args, "no_prefix_cache", False):
        native.log("note: exact Inkling prefix cache is off (--no-prefix-cache)")
        return None
    if getattr(args, "prompt_cache_dir", None):
        native.log("note: using the native --prompt-cache-dir cache instead of the exact Inkling cache")
        return None
    # native.serve also sets this to zero on authenticated and non-loopback listeners.
    if not args.prompt_cache:
        return None
    from inkling_cache import InklingPrefixCache

    storage = args.inkling_prefix_storage
    disk_mb = args.inkling_prefix_disk_mb if storage == "temporary-file" else None
    cache = InklingPrefixCache(engine.m, budget, storage, disk_mb)
    files = f", {disk_mb} MB files" if disk_mb is not None else ""
    native.log(f"exact Inkling prefix cache: {budget} MB resident{files}")
    engine.prompt_cache = engine.exact_cache = cache
    return cache


class ExactCacheEngine(native.Engine):
    def _load(self, args):
        super()._load(args)
        install_exact_cache(self, args)

    def _run(self, job, emit, gone):
        cache = getattr(self, "exact_cache", None)
        split = self.m.split
        if cache is None or split is None:
            return super()._run(job, emit, gone)
        # A long tool header can move the effort marker past the first prefill chunk.
        # Run the decoder and prefix lookup under the same full-prompt router.
        previous = split.router_mode_override
        cache.router = split.detect_router_mode(job["ids"])
        split.router_mode_override = cache.router
        try:
            return super()._run(job, emit, gone)
        finally:
            split.router_mode_override = previous


def make_handler(engine, model_id, *, wait_capacity=8, wait_seconds=300, **options):
    if engine.max_concurrent != 1:
        return upstream_handler(engine, model_id, **options)

    queue = GenerationQueue(wait_capacity, wait_seconds)

    class HTTPView:
        # Upstream bounds HTTP connections separately. Let validated requests reach
        # our queue while the real engine continues to run a single generation.
        max_concurrent = 1 + 16  # native.serve's connection limit for a serial engine

        def __getattr__(self, name):
            return getattr(engine, name)

    class Handler(upstream_handler(HTTPView(), model_id, **options)):
        def _admit(self, operation, *args):
            admission = queue.acquire(self._gone)
            if admission == "ready":
                try:
                    return operation(*args)
                finally:
                    queue.release()
            if admission != "disconnected":
                message = "model queue is full" if admission == "full" else "model queue wait timed out"
                self._error(503, message, "server_overloaded")

        # Upstream authenticates and validates the body before these hooks. Both
        # routes use the same tokenizer and must serialize before model preparation.
        def _generate(self, req, api_kind):
            self._admit(super()._generate, req, api_kind)

        def _tokenizer_response(self, utility, operation, req):
            self._admit(super()._tokenizer_response, utility, operation, req)

        def do_GET(self):
            if self.path.split("?")[0].rstrip("/") in ("/health", "/v1/health"):
                if self._authorized():
                    self._json(200, {"status": "ok", "queue": queue.status()})
                return
            super().do_GET()

    return Handler


def main(argv=None):
    parser = ArgumentParser(prog="tools_server", description=__doc__)
    native.add_serve_args(parser)
    add_cache_args(parser)
    parser.set_defaults(prompt_cache=None)
    args = parser.parse_args(argv)
    validate(args)
    if args.no_prefix_cache:
        args.prompt_cache = 0
    elif args.prompt_cache is None:
        args.prompt_cache = int(args.inkling_prefix_cache_mb > 0)
    from runtime_mlx import inkling
    from inkling_generate import stream_with_answer_budget

    # Native Engine._run imports this public entry point for each serial request.
    inkling.stream_serial = stream_with_answer_budget
    native.Engine = ExactCacheEngine
    return native.serve(args)


if __name__ == "__main__":
    import mlx.core as mx
    mx.set_cache_limit(0)
    native.make_handler = make_handler
    raise SystemExit(main())
