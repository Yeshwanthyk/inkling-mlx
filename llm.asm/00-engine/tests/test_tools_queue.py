"""Drive the actual native HTTP handler with a controllable CPU-only generation."""
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
import json
from pathlib import Path
import sys
from threading import Event, Thread
import time
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime/mlx"))
from tools_server import make_handler, native


class Engine:
    max_concurrent = 1
    args = SimpleNamespace(context=73728)

    def __init__(self):
        self.release = Event()
        self.started = Event()
        self.order = []

    def prepare(self, req):
        return req["messages"][0]["content"]

    def run(self, job, emit, gone):
        self.order.append(job)
        if job == "hold":
            self.started.set()
            self.release.wait(8)
        emit("content", job)
        return {}, "stop"

    def tokenize(self, content, add_special_tokens=False):
        return [1, 2]


class QueueTests(unittest.TestCase):
    def start(self, timeout=3):
        self.engine = Engine()
        handler = make_handler(self.engine, "inkling-mini", wait_capacity=2, wait_seconds=timeout)
        server = native.BoundedHTTPServer(("127.0.0.1", 0), handler)
        self.port = server.server_port
        listener = Thread(target=server.serve_forever, daemon=True)
        listener.start()
        self.pool = ThreadPoolExecutor(max_workers=4)
        self.addCleanup(server.server_close)
        self.addCleanup(listener.join, 3)
        self.addCleanup(server.shutdown)
        self.addCleanup(self.pool.shutdown)
        self.addCleanup(self.engine.release.set)
        self.first = self.pool.submit(self.chat, "hold")
        self.assertTrue(self.engine.started.wait(3))

    def request(self, path, body=None):
        con = HTTPConnection("127.0.0.1", self.port, timeout=6)
        try:
            con.request("GET" if body is None else "POST", path, None if body is None else json.dumps(body),
                        headers={"Content-Type": "application/json"})
            resp = con.getresponse()
            return resp.status, json.loads(resp.read())
        finally:
            con.close()

    def chat(self, text):
        return self.request("/v1/chat/completions", {"messages": [{"role": "user", "content": text}]})

    def wait_state(self, waiting, active=1):
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            code, result = self.request("/health")
            if code == 200 and (result["queue"]["active"], result["queue"]["waiting"]) == (active, waiting):
                return
            time.sleep(.01)
        self.fail(f"expected {active} active and {waiting} waiting, got {result}")

    def test_fifo_and_capacity(self):
        self.start()
        second = self.pool.submit(self.chat, "second")
        self.wait_state(1)
        third = self.pool.submit(self.chat, "third")
        self.wait_state(2)
        self.assertEqual(self.chat("overflow")[1]["error"]["message"], "model queue is full")
        self.assertEqual(self.engine.order, ["hold"])
        self.engine.release.set()
        self.assertEqual([job.result()[0] for job in (self.first, second, third)], [200] * 3)
        self.assertEqual(self.engine.order, ["hold", "second", "third"])
        self.wait_state(0, 0)

    def test_cancelled_client_never_generates(self):
        self.start()
        con = HTTPConnection("127.0.0.1", self.port, timeout=3)
        con.request("POST", "/v1/chat/completions", json.dumps({"messages": [{"role": "user", "content": "cancel"}]}),
                    headers={"Content-Type": "application/json"})
        self.wait_state(1)
        con.close()
        self.wait_state(0)
        self.engine.release.set()
        self.assertEqual(self.first.result()[0], 200)
        self.assertEqual(self.chat("next")[0], 200)
        self.assertEqual(self.engine.order, ["hold", "next"])

    def test_tokenizer_waits_and_timeout_releases_ticket(self):
        self.start(timeout=.15)
        code, result = self.request("/tokenize", {"content": "abc"})
        self.assertEqual(code, 503)
        self.assertEqual(result["error"]["message"], "model queue wait timed out")
        self.wait_state(0)
        self.engine.release.set()
        self.assertEqual(self.first.result()[0], 200)
        self.assertEqual(self.request("/tokenize", {"content": "abc"})[0], 200)
        self.wait_state(0, 0)


if __name__ == "__main__":
    unittest.main()
