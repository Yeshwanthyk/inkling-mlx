"""Run the pinned native Pi tool server with bounded waiting for its single model."""
from collections import deque
from threading import Condition
from time import monotonic

from runtime_mlx import server as native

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


if __name__ == "__main__":
    import mlx.core as mx
    mx.set_cache_limit(0)
    native.make_handler = make_handler
    raise SystemExit(native.main())
