"""CPU checks for the exact file cache behind the native serial Pi tool server.

The native HTTP route, its bounded queue and the cache policy are real. The model
and `_prefill` are CPU stubs, so no weights or Metal are touched.
"""
from http.client import HTTPConnection
import json
from pathlib import Path
import sys
from threading import Thread
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime/mlx"))

import mlx.core as mx

import inkling_cache
from tools_server import ExactCacheEngine, install_exact_cache, main, make_handler, native, validate


def setUpModule():
    mx.set_default_device(mx.cpu)


class State:
    """A decoder state whose retained tensor is a real MLX array, so files round-trip."""

    KV_BYTES = 8

    def __init__(self, pos=0):
        self.pos = pos
        self.kv = mx.zeros(pos * self.KV_BYTES, dtype=mx.uint8)
        self.l18_state = None
        self._spec_recording = False

    @property
    def state(self):
        return [self.kv]

    def clone(self):
        clone = State(self.pos)
        clone.kv = mx.array(self.kv)
        return clone


class Model:
    split = None

    def make_cache(self):
        return State()


def fake_prefill(m, ids, state, *, ordered, prefill_chunk, pos0=0, output_head=True, tap_visits=()):
    """Advance the stub state as the real `_prefill` would."""
    state.pos = pos0 + len(ids)
    state.kv = mx.zeros(state.pos * State.KV_BYTES, dtype=mx.uint8)
    return None, state, None, pos0


def options(**changes):
    base = dict(inkling_prefix_cache_mb=16, inkling_prefix_storage="temporary-file",
                inkling_prefix_disk_mb=4000, prompt_cache_dir=None, device="mlx", drafter=None,
                host="127.0.0.1", prompt_cache=1)
    base.update(changes)
    return SimpleNamespace(**base)


class Engine:
    max_concurrent = 1

    def __init__(self):
        self.m = Model()
        self.scheduler = None
        self.args = SimpleNamespace(context=8192)
        self.prompt_cache = None


class CacheWiringTests(unittest.TestCase):
    def test_defaults_install_separate_resident_and_file_budgets(self):
        engine = Engine()
        cache = install_exact_cache(engine, options())
        self.assertIs(engine.prompt_cache, cache)
        self.assertIs(engine.exact_cache, cache)
        self.assertEqual(cache.max_bytes, 16_000_000)
        self.assertEqual(cache.file_max_bytes, 4_000_000_000)
        self.assertEqual((cache.storage, len(cache.entries)), ("temporary-file", 0))

    def test_disabled_native_disk_and_batched_modes_keep_the_native_cache(self):
        sentinel = object()
        for args, engine in ((options(inkling_prefix_cache_mb=0), Engine()),
                             (options(no_prefix_cache=True), Engine()),
                             (options(prompt_cache_dir="/tmp/lamq"), Engine())):
            engine.prompt_cache = sentinel
            self.assertIsNone(install_exact_cache(engine, args))
            self.assertIs(engine.prompt_cache, sentinel)
            self.assertIsNone(getattr(engine, "exact_cache", None))
        batched = Engine()
        batched.scheduler = object()
        batched.prompt_cache = sentinel
        self.assertIsNone(install_exact_cache(batched, options()))
        self.assertIs(batched.prompt_cache, sentinel)
        shared = Engine()
        shared.prompt_cache = sentinel
        self.assertIsNone(install_exact_cache(shared, options(prompt_cache=0)))
        self.assertIs(shared.prompt_cache, sentinel)

    def test_launcher_honors_each_cache_disable_flag(self):
        for flags, expected in (([], 1), (["--prompt-cache", "0"], 0),
                                (["--inkling-prefix-cache-mb", "0"], 0), (["--no-prefix-cache"], 0)):
            with self.subTest(flags=flags), patch.object(native, "Engine"), patch.object(native, "serve") as serve:
                main(["model", *flags])
                self.assertEqual(serve.call_args.args[0].prompt_cache, expected)

    def test_pi_and_assembly_share_the_visible_answer_reserve(self):
        from runtime_mlx import inkling
        import inkling_generate
        with patch.object(native, "Engine"), patch.object(native, "serve"), patch.object(inkling, "stream_serial"):
            main(["model"])
            self.assertIs(inkling.stream_serial, inkling_generate.stream_with_answer_budget)
            with patch.object(inkling_generate, "stream_serial") as generate:
                for total, explicit, expected in ((8192, None, 8128), (64, None, 60), (32, 12, 12), (1, None, 0)):
                    inkling.stream_serial("model", [7], max_tokens=total, max_thinking_tokens=explicit, temp=0)
                    generate.assert_called_with("model", [7], max_tokens=total, max_thinking_tokens=expected, temp=0)

    def test_memory_storage_keeps_one_budget(self):
        cache = install_exact_cache(Engine(), options(inkling_prefix_storage="memory"))
        self.assertIsNone(cache.file_max_bytes)

    def test_engine_load_installs_the_exact_cache(self):
        engine = ExactCacheEngine.__new__(ExactCacheEngine)

        def load(target, args):
            target.m, target.scheduler = Model(), None

        with patch.object(native.Engine, "_load", load):
            ExactCacheEngine._load(engine, options())
        self.assertIsInstance(engine.prompt_cache, inkling_cache.InklingPrefixCache)
        self.assertIs(engine.prompt_cache, engine.exact_cache)

    def test_limits_and_unqualified_runtimes_are_refused(self):
        for args in (options(inkling_prefix_cache_mb=-1),
                     options(inkling_prefix_disk_mb=0),
                     options(device="cuda"),
                     options(drafter="dspark")):
            with self.subTest(args=args), self.assertRaises(SystemExit):
                validate(args)
        validate(options(inkling_prefix_cache_mb=0))

    def test_engine_runs_with_full_prompt_router_and_restores_it_after_error(self):
        engine = ExactCacheEngine.__new__(ExactCacheEngine)
        split = SimpleNamespace(router_mode_override=None, detect_router_mode=lambda ids: "effort0" if ids[-1] == 7 else "he")
        engine.m = SimpleNamespace(split=split)
        engine.exact_cache = inkling_cache.InklingPrefixCache(engine.m, 16)
        def run(_, job, emit, gone):
            self.assertEqual(split.router_mode_override, "effort0")
            self.assertEqual(engine.exact_cache.router, "effort0")
            raise RuntimeError("client disconnected")
        with patch.object(native.Engine, "_run", run), self.assertRaisesRegex(RuntimeError, "client disconnected"):
            engine._run({"ids": [1] * 100 + [7]}, None, None)
        self.assertIsNone(split.router_mode_override)


class RouteEngine:
    """Drive the real native HTTP route through the installed exact cache."""

    max_concurrent = 1

    def __init__(self):
        self.m = Model()
        self.args = SimpleNamespace(context=8192)
        self.exact_cache = install_exact_cache(self, options())

    def prepare(self, req):
        content = req["messages"][0]["content"]
        ids = [200_000 + i for i in range(len(content))]
        return {"ids": ids, "effort": "medium", "tool_names": (),
                "max_tokens": 8, "temp": 0.0, "top_p": 1.0, "top_k": 0, "use_cache": True}

    def run(self, job, emit, gone):
        _, _, _, _, reused = self.exact_cache.prefill(self.m, job["ids"], ordered=False, prefill_chunk=64)
        emit("content", "ok")
        usage = {"prompt_tokens": len(job["ids"]), "completion_tokens": 1, "total_tokens": len(job["ids"]) + 1,
                 "prompt_tokens_details": {"cached_tokens": reused}}
        return usage, "stop"


class RouteTests(unittest.TestCase):
    def setUp(self):
        self.patch = patch.object(inkling_cache, "_prefill", fake_prefill)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.engine = RouteEngine()
        handler = make_handler(self.engine, "inkling-mini")
        self.server = native.BoundedHTTPServer(("127.0.0.1", 0), handler)
        self.port = self.server.server_port
        listener = Thread(target=self.server.serve_forever, daemon=True)
        listener.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(listener.join, 3)
        self.addCleanup(self.server.shutdown)

    def chat(self, content):
        con = HTTPConnection("127.0.0.1", self.port, timeout=6)
        try:
            body = {"messages": [{"role": "user", "content": content}], "max_tokens": 8}
            con.request("POST", "/v1/chat/completions", json.dumps(body), headers={"Content-Type": "application/json"})
            resp = con.getresponse()
            return resp.status, json.loads(resp.read())
        finally:
            con.close()

    def test_repeat_reports_the_file_checkpoint_on_the_real_route(self):
        content = "x" * 1200
        first, second = self.chat(content), self.chat(content)
        self.assertEqual(first[0], 200)
        self.assertEqual(first[1]["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
        self.assertEqual(second[0], 200)
        reused = second[1]["usage"]["prompt_tokens_details"]["cached_tokens"]
        self.assertGreater(reused, 1000)
        cache = self.engine.exact_cache
        self.assertEqual(len(cache.entries), 1)
        self.assertIsInstance(cache.entries[0].state, inkling_cache.FileCheckpoint)
        self.assertGreater(cache.file_bytes, 0)


if __name__ == "__main__":
    unittest.main()
