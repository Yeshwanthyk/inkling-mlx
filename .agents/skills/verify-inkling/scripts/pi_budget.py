"""Capture real Pi request budgets on loopback before running a long GPU benchmark."""
import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import subprocess
import tempfile
import threading

from pi_context import DEFAULT_AGENT_DIR, MARKER, ROOT, archive_document, load_tokenizer, pi_command


class RequestRecorder(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append(body)
        # A non-retryable response ends the real Pi request without executing a model.
        self.send_error(422, "Pi request envelope captured")

    def log_message(self, *_):
        pass


def capture(server, agent_dir, tokenizer, effort, prompt):
    server.requests.clear()
    subprocess.run(pi_command(effort, agent_dir), input=prompt, cwd=ROOT, text=True,
                   capture_output=True, timeout=30)
    if len(server.requests) != 1:
        raise RuntimeError(f"expected one local Pi request, captured {len(server.requests)}")
    body, = server.requests
    for message in body["messages"]:
        if isinstance(message["content"], list):
            message["content"] = "".join(block["text"] for block in message["content"])
    rendered = tokenizer.apply_chat_template(body["messages"], tokenize=False, add_generation_prompt=True,
                                            reasoning_effort=body["reasoning_effort"])
    return dict(prompt_tokens=len(tokenizer.encode(rendered, add_special_tokens=False)),
                max_tokens=body["max_tokens"], effort=body["reasoning_effort"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tokens", required=True, type=int)
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--effort", required=True, choices=("medium", "high"))
    ap.add_argument("--window", type=int, help="test a candidate Pi window in a temporary agent directory")
    args = ap.parse_args()
    config = json.loads((DEFAULT_AGENT_DIR / "models.json").read_text())
    provider = config["providers"]["inkling-local"]
    model = next(item for item in provider["models"] if item["id"] == "inkling-mini")
    if args.window is not None:
        model["contextWindow"] = args.window
    tok = load_tokenizer(ROOT / "models/inkling-5.4")
    with HTTPServer(("127.0.0.1", 0), RequestRecorder) as server, tempfile.TemporaryDirectory() as directory:
        agent = Path(directory)
        provider["baseUrl"] = f"http://127.0.0.1:{server.server_port}/v1"
        (agent / "models.json").write_text(json.dumps({"providers": {"inkling-local": provider}}))
        (agent / "settings.json").write_bytes((DEFAULT_AGENT_DIR / "settings.json").read_bytes())
        server.requests = []
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            marker = capture(server, agent, tok, args.effort, MARKER)
            content, _, _ = archive_document(tok, args.tokens, args.seed, marker["prompt_tokens"])
            fresh = capture(server, agent, tok, args.effort, content)
        finally:
            server.shutdown()
            thread.join()
    passed = fresh == dict(prompt_tokens=args.tokens, max_tokens=8192, effort=args.effort)
    print(json.dumps(dict(passed=passed, window=model["contextWindow"], fresh=fresh)))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
