"""Check the optional Inkling idle unload on CPU: a stand-in loader, no weights and no GPU.

`InklingWeights` owns the lifetime the serial loop drives. The adapter's real frame loop
runs over in-memory and socket streams, so this covers the idle window, the reload the
next request pays for, the checkpoint rebinding, a live request that keeps the weights,
and the feature-off path that leaves the loaded model resident.
"""
import io
from pathlib import Path
import socket
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime" / "mlx"))

import adapter

IDLE = 0.1


class FakeRuntime:
    """Enough of `Runtime` for the lifetime owner: a model with an `inner`."""

    def __init__(self, model_path):
        self.model_path = Path(model_path)
        self.model = SimpleNamespace(inner=SimpleNamespace(split=None))


class FakeCache:
    """Stands in for `InklingPrefixCache`, whose checkpoints are rebound on each load."""

    def __init__(self):
        self.model = None
        self.entries = ["retained checkpoint"]


class Stub:
    """An Inkling backend with two tokens per request, counting every load."""

    def __init__(self):
        self.cache = FakeCache()
        self.loads = 0
        self.weights = None

    def load(self, model_path):
        self.loads += 1
        return FakeRuntime(model_path)

    def backend(self, model_path, prefill_step, prefix_cache, thinking_limit, prefix_storage, idle_seconds=None, prefix_disk_mb=None):
        self.weights = adapter.InklingWeights(model_path, idle_seconds, self.load)
        self.weights.bind(self.cache)
        return FakeTokenizer(), 4096, self.begin, self.weights

    def begin(self, ids, limit, temperature):
        self.weights.acquire()

        def pieces():
            yield b"first"
            yield b"second"

        return pieces(), 0


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [7, 7, 7, 7]


def wait_until(predicate, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def send_frame(sink, kind, request, payload=b""):
    sink.write(adapter.HEADER.pack(kind, len(payload), request) + payload)
    sink.flush()


def read_frame(source):
    header = source.read(adapter.HEADER.size)
    assert len(header) == adapter.HEADER.size, header
    kind, size, request = adapter.HEADER.unpack(header)
    return kind, request, source.read(size)


def model_dir(root):
    path = Path(root) / "inkling-stub"
    path.mkdir()
    (path / "manifest.json").write_text('{"format": "inkling2-packed-1"}')
    (path / "config.json").write_text('{"text_config": {"model_max_length": 4096}}')
    return str(path)


def check_lifetime():
    loads = []

    def load(model_path):
        loads.append(model_path)
        return FakeRuntime(model_path)

    cache = FakeCache()
    weights = adapter.InklingWeights("stub", IDLE, load)
    weights.bind(cache)
    assert len(loads) == 1 and weights.runtime is not None
    assert cache.model is weights.runtime.model.inner

    runtime = weights.acquire()
    assert runtime is weights.runtime
    assert weights.release() is False, "a live request keeps its weights"
    assert weights.runtime is runtime

    weights.end()
    assert weights.release() is True
    assert weights.runtime is None and cache.model is None, "release frees weights and unbinds checkpoints"
    assert cache.entries == ["retained checkpoint"], "a release keeps the retained prefix itself"

    reloaded = weights.acquire()
    assert len(loads) == 2 and reloaded is not runtime
    assert cache.model is reloaded.model.inner, "a reload rebinds the retained checkpoint"
    weights.end()

    resident = adapter.InklingWeights("stub", None, load)
    assert resident.release() is True and len(loads) == 3
    print("PASS idle release frees and unbinds, a live request cannot, and a reload rebinds the cache")


def check_wait_quiet():
    host, client = socket.socketpair()
    with host, client:
        source = host.makefile("rb")
        weights = adapter.InklingWeights("stub", IDLE, lambda path: FakeRuntime(path))
        start = time.monotonic()
        weights.wait_quiet(source)
        assert time.monotonic() - start >= IDLE * 0.5
        assert weights.runtime is None, "a quiet stream releases the weights"

        weights.acquire()
        weights.end()
        client.sendall(b"h")
        weights.wait_quiet(source)
        assert weights.runtime is not None, "a starting frame keeps the weights for its request"

        quiet = adapter.InklingWeights("stub", 0, lambda path: FakeRuntime(path))
        quiet.wait_quiet(io.BytesIO())
        assert quiet.runtime is None, "a zero window releases without waiting"

        unpollable = adapter.InklingWeights("stub", IDLE, lambda path: FakeRuntime(path))
        unpollable.wait_quiet(io.BytesIO())
        assert unpollable.runtime is not None and unpollable.warned
    print("PASS quiet streams release, a starting frame does not, and an unpollable stream keeps the weights")


def check_feature_off(root):
    stub = Stub()
    source, sink = io.BytesIO(), io.BytesIO()
    send_frame(source, adapter.BEGIN, 1, adapter.OPTIONS.pack(8, 0.0) + b"hello")
    send_frame(source, adapter.NEXT, 1)
    send_frame(source, adapter.NEXT, 1)
    send_frame(source, adapter.NEXT, 1)
    source.seek(0)
    with patch.object(adapter, "inkling_backend", stub.backend):
        adapter.serve(source, sink, root, 64, None, 0, 1024, None, "temporary-file", None)
    sink.seek(0)
    replies = [read_frame(sink) for _ in range(4)]
    assert [kind for kind, _, _ in replies] == [adapter.READY, adapter.TOKEN, adapter.TOKEN, adapter.END], replies
    assert stub.loads == 1 and stub.weights.runtime is not None, "the default keeps the model resident"
    assert stub.weights.active is False
    print("PASS the default feature-off server keeps one load across a whole request")


def check_io_error_keeps_server_alive(root):
    stub = Stub()
    source, sink = io.BytesIO(), io.BytesIO()
    for request in [1, 2]:
        send_frame(source, adapter.BEGIN, request, adapter.OPTIONS.pack(8, 0.0) + b"hello")
    send_frame(source, adapter.NEXT, 2)
    source.seek(0)
    def tokens():
        yield b"ok"

    retry = [OSError("checkpoint read failed"), (tokens(), 0)]
    with patch.object(stub, "begin", side_effect=retry), patch.object(adapter, "inkling_backend", stub.backend):
        adapter.serve(source, sink, root, inkling_prefix_cache_mb=16,
                      inkling_prefix_storage="temporary-file", inkling_prefix_disk_mb=4000)
    sink.seek(0)
    assert [read_frame(sink)[:2] for _ in range(3)] == [(adapter.ERROR, 1), (adapter.READY, 2), (adapter.TOKEN, 2)]
    print("PASS a request I/O failure sends ERROR and the same server serves the next request")


def check_unpollable_stream(root):
    stub = Stub()
    source, sink = io.BytesIO(), io.BytesIO()
    send_frame(source, adapter.BEGIN, 1, adapter.OPTIONS.pack(8, 0.0) + b"hello")
    send_frame(source, adapter.NEXT, 1)
    source.seek(0)
    with patch.object(adapter, "inkling_backend", stub.backend):
        adapter.serve(source, sink, root, 64, None, 0, 1024, None, "temporary-file", IDLE)
    assert stub.loads == 1 and stub.weights.runtime is not None
    assert stub.weights.warned, "an unpollable stream says why it kept the weights"
    print("PASS an unpollable engine stream keeps the weights instead of thrashing")


def check_serial_loop(root):
    stub = Stub()
    host, client = socket.socketpair()
    errors = []

    def run():
        try:
            with host, host.makefile("rb") as source, host.makefile("wb") as sink:
                with patch.object(adapter, "inkling_backend", stub.backend):
                    adapter.serve(source, sink, root, 64, None, 0, 1024, None, "temporary-file", IDLE)
        except BaseException as exc:  # reported after the loop returns
            errors.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    with client, client.makefile("rb") as replies, client.makefile("wb") as requests:
        assert wait_until(lambda: stub.weights is not None), "the loop loads before it reads a frame"
        assert wait_until(lambda: stub.weights.runtime is None), "an idle server releases its startup load"
        assert stub.loads == 1

        send_frame(requests, adapter.BEGIN, 1, adapter.OPTIONS.pack(8, 0.0) + b"hello")
        kind, request, data = read_frame(replies)
        assert (kind, request) == (adapter.READY, 1) and data == (4).to_bytes(4, "little") + (0).to_bytes(4, "little")
        assert stub.loads == 2 and stub.weights.active, "a request reloads and owns the weights"

        time.sleep(IDLE * 3)
        assert stub.weights.runtime is not None, "a live request is never unloaded"
        send_frame(requests, adapter.NEXT, 1)
        assert read_frame(replies) == (adapter.TOKEN, 1, b"first")
        send_frame(requests, adapter.NEXT, 1)
        assert read_frame(replies) == (adapter.TOKEN, 1, b"second")
        send_frame(requests, adapter.NEXT, 1)
        assert read_frame(replies) == (adapter.END, 1, b"")
        assert stub.weights.active is False

        assert wait_until(lambda: stub.weights.runtime is None), "the completed request's weights expire"
        send_frame(requests, adapter.BEGIN, 2, adapter.OPTIONS.pack(8, 0.0) + b"hello")
        assert read_frame(replies)[:2] == (adapter.READY, 2)
        assert stub.loads == 3, "the next request pays one reload"
    thread.join(timeout=5)
    assert not thread.is_alive() and not errors, errors
    print("PASS the serial loop releases between requests, reloads on BEGIN and never drops a live one")


def test_idle_contract():
    check_lifetime()
    check_wait_quiet()
    with tempfile.TemporaryDirectory() as root:
        path = model_dir(root)
        check_feature_off(path)
        check_io_error_keeps_server_alive(path)
        check_unpollable_stream(path)
        check_serial_loop(path)


if __name__ == "__main__":
    test_idle_contract()
