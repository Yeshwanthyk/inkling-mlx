"""Byte-bounded, process-local checkpoints for Inkling's serial MLX decoder."""
from array import array
from dataclasses import dataclass

from runtime_mlx.inkling.generate import _prefill

# Prompt tokens kept behind the checkpoint so an editable tail stays cheap. A fresh
# document leaves at most `TAIL_TOKENS + chunk` tokens to replay at its original end.
TAIL_TOKENS = 32


@dataclass(eq=False)
class Snapshot:
    tokens: array
    router: str | None
    state: object
    size: int


class InklingPrefixCache:
    """Keep one reusable checkpoint per document and router, ordered by last use.

    The checkpoint sits on a prefill chunk boundary just before the editable tail, so it
    never splits the prompt's native chunk partition. Because that boundary is aligned,
    the retained state is a function of the token prefix alone: a retry can replay the
    short tail. An appended turn advances that checkpoint and returns the memory
    previously occupied by its ancestor.
    """

    def __init__(self, model, budget_mb):
        self.model = model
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

    def save(self, ids, end, state, previous):
        tokens = array("I", ids[:end])
        size = sum(a.nbytes for a in state.state) + len(tokens) * tokens.itemsize
        if state.l18_state is not None:
            size += state.l18_state.prompt_h_sum.nbytes
            if state.l18_state.cached_prompt_e is not None:
                size += state.l18_state.cached_prompt_e.nbytes
        if size > self.max_bytes:
            return None
        # Replace the state this longer snapshot extends, including when an
        # appended turn crosses the next chunk boundary. Keep unrelated branches.
        if previous is not None:
            self.entries.remove(previous)
        while self.entries and (self.nbytes + size > self.max_bytes or len(self.entries) >= 4):
            self.entries.pop(0)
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

        # One checkpoint before the editable tail, on a native prefill chunk boundary so the
        # rest of the prompt keeps the chunk partition an uncheckpointed prefill would use.
        anchor = 0
        if end >= 512 and isinstance(prefill_chunk, int) and prefill_chunk > 0:
            anchor = ((end - TAIL_TOKENS) // prefill_chunk) * prefill_chunk
        # A prompt too short for an anchor keeps the exact end, so a retry reruns one token.
        boundary = anchor if anchor >= TAIL_TOKENS else end
        if boundary >= TAIL_TOKENS and boundary > start:
            _, state, _, _ = _prefill(m, ids[start:boundary], state, ordered=False,
                                      prefill_chunk=prefill_chunk, pos0=start, output_head=False)
            self.save(ids, boundary, state, hit)
            start = boundary
        out, state, taps, pos = _prefill(m, ids[start:], state, ordered=ordered,
                                         prefill_chunk=prefill_chunk, pos0=start)
        return out, state, taps, pos, reused
