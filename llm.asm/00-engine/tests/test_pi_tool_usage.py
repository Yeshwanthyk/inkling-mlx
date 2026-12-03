"""Replay a cold Pi turn that invoked a tool before answering."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / ".agents/skills/verify-inkling/scripts"))
from pi_context import ask, check_native_turns


def main():
    receipt = json.loads((ROOT / "results/native-pi-tools-131072-s31.json").read_text())
    log = []
    args = SimpleNamespace(read_tool=True, effort="medium", agent_dir=Path("."))
    for name in ("fresh", "tool", "follow_up"):
        events = []
        original = receipt[name]
        for r in original["requests"]:
            n, reused, out = r["prompt_tokens"], r["cached_tokens"], r["generated_tokens"]
            s = r["server"]
            log.append(f"prompt {n} tok (cached {reused}, prefill {s['prefill_s']}s) | "
                       f"gen {out} tok ({s['decode_tokens_per_s']} tok/s) | peak {s['mlx_peak_gb']} GB")
            content = [dict(type="toolCall", name=tool) for tool in r["calls"]]
            if not content:
                content = [dict(type="text", text=original["reply"])]
            usage = dict(input=n - reused, cacheRead=reused, cacheWrite=0, output=out)
            message = dict(role="assistant", thinkingLevel="medium", stopReason=r["stop_reason"],
                           content=content, usage=usage)
            events.append(json.dumps(dict(type="message_end", message=message)))
        with patch("pi_context.subprocess.run", return_value=SimpleNamespace(returncode=0, stdout="\n".join(events))):
            turn = ask(args, "fixture")
        assert turn["reply"] == original["reply"]
        turn["correct"] = original["correct"]
        receipt[name] = turn
    check_native_turns(receipt, "\n".join(log))
    assert receipt["passed"] and receipt["fresh_input_tokens_per_s"] == 113.9
    receipt["fresh"]["requests"].pop(0)
    check_native_turns(receipt)
    assert not receipt["passed"], "a cached continuation cannot stand in for the cold read"
    print("PASS: intermediate tool-call accounting, native log reconciliation and cold-read rejection")


if __name__ == "__main__":
    main()
