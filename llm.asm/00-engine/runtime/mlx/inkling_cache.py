"""Byte-bounded, process-local checkpoints for Inkling's serial MLX decoder."""
from array import array
from dataclasses import dataclass

from runtime_mlx.inkling.generate import _prefill


@dataclass(eq=False)
class Snapshot:
    tokens: array
    router: str | None
    state: object
    size: int


class InklingPrefixCache:
    """Keep a reusable document prefix and recent turn ends, ordered by last use."""

    def __init__(self, model, user_token, budget_mb):
        self.model = model
        self.user_token = user_token
        self.max_bytes = budget_mb * 1_000_000
        self.entries = []
        self.router = None

    @property
    def nbytes(self):
        return sum(s.size for s in self.entries)

    def match(self, ids):
        tokens = memoryview(array("I", ids))
        return max((s for s in self.entries if s.router == self.router
                    and len(s.tokens) < len(ids) and tokens[:len(s.tokens)] == memoryview(s.tokens)),
                   key=lambda s: len(s.tokens), default=None)

    def save(self, ids, end, state, protect=None):
        tokens = array("I", ids[:end])
        size = sum(a.nbytes for a in state.state) + len(tokens) * tokens.itemsize
        if state.l18_state is not None:
            size += state.l18_state.prompt_h_sum.nbytes
            if state.l18_state.cached_prompt_e is not None:
                size += state.l18_state.cached_prompt_e.nbytes
        if size + (protect.size if protect else 0) > self.max_bytes:
            return None
        while self.entries and (self.nbytes + size > self.max_bytes or len(self.entries) >= 4):
            self.entries.remove(next(s for s in self.entries if s is not protect))
        snapshot = Snapshot(tokens, self.router, state.clone(), size)
        self.entries.append(snapshot)
        return snapshot

    def prefill(self, m, prompt_ids, *, ordered, prefill_chunk, tap_visits=(), drafter=None):
        if m is not self.model or tap_visits or drafter is not None:
            raise ValueError("Inkling checkpoints belong to one serial model")
        ids = list(prompt_ids)
        hit = self.match(ids)
        if hit is not None:
            self.entries.remove(hit)
            self.entries.append(hit)
        reused = len(hit.tokens) if hit else 0
        state = hit.state.clone() if hit else m.make_cache()
        start = reused
        end = len(ids) - 1

        # A final question changes more often than the document or earlier turns.
        # Prefer a real user-turn boundary. A single long user turn gets an aligned
        # checkpoint before the editable tail, preserving the native chunk partition.
        anchor = 0
        if end >= 512:
            last_user = next((i for i in range(end, -1, -1) if ids[i] == self.user_token), 0)
            anchor = last_user if last_user >= end // 2 else ((end - 32) // prefill_chunk) * prefill_chunk

        protected = hit if hit and start == anchor else None
        for boundary in dict.fromkeys((anchor, end)):
            if boundary <= start or boundary < 32:
                continue
            _, state, _, _ = _prefill(m, ids[start:boundary], state, ordered=False,
                                      prefill_chunk=prefill_chunk, pos0=start, output_head=False)
            saved = self.save(ids, boundary, state, protect=protected)
            if boundary == anchor:
                protected = saved
            start = boundary
        out, state, taps, pos = _prefill(m, ids[start:], state, ordered=ordered,
                                         prefill_chunk=prefill_chunk, pos0=start)
        return out, state, taps, pos, reused
