"""Byte-bounded, process-local checkpoints for Inkling's serial MLX decoder."""
from array import array
from copy import copy
from dataclasses import dataclass
from tempfile import TemporaryFile

import mlx.core as mx
from mlx.utils import tree_map

from runtime_mlx.inkling.generate import _prefill

# Prompt tokens kept behind the checkpoint so an editable tail stays cheap. A fresh
# document leaves at most `TAIL_TOKENS + chunk` tokens to replay at its original end.
TAIL_TOKENS = 32
# A short follow-up can cross the next chunk boundary by just a few tokens.
# The old prefix stays exact; replacing it would copy the entire decoder state.
MIN_CHECKPOINT_ADVANCE = 512


@dataclass(frozen=True)
class TensorSlot:
    name: str


class FileCheckpoint:
    """Store the live decoder tensors synchronously while its serial prefill is paused.

    Restoring rebuilds fresh containers. The decoder config is shared, and its mutable
    per-request L18 state gets a new copy, as in the pinned runtime's in-memory clone.
    """

    def __init__(self, state):
        if state._spec_recording:
            raise ValueError("cannot save a checkpoint during speculative verification")
        tensors = {}

        def archive(value):
            if isinstance(value, mx.array):
                name = str(len(tensors))
                tensors[name] = value
                return TensorSlot(name)
            return value

        # tree_map creates new containers for mutable per-layer offsets and lengths.
        # L18 holds NumPy arrays inside a custom object and needs its own copy.
        template = tree_map(archive, vars(state))
        if state.l18_state is not None:
            template["l18_state"] = state.l18_state.clone()
        # macOS unlinks the scratch file immediately. Closing the last handle releases it.
        self.file = TemporaryFile()
        try:
            mx.save_safetensors(self.file, tensors)
            self.nbytes = self.file.tell()
        except BaseException:
            self.file.close()
            raise
        self.template = copy(state)
        self.template.__dict__ = template

    def clone(self):
        self.file.seek(0)
        tensors = mx.load(self.file, format="safetensors")
        restored = copy(self.template)
        restored.__dict__ = tree_map(lambda value: tensors[value.name] if isinstance(value, TensorSlot) else value,
                                     vars(self.template))
        if restored.l18_state is not None:
            restored.l18_state = restored.l18_state.clone()
        mx.eval(*restored.state)
        return restored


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
    short tail. Short turns reuse that checkpoint. Once the prefix advances by 512 tokens,
    the new checkpoint replaces its ancestor.
    """

    def __init__(self, model, budget_mb, storage="memory"):
        self.model = model
        self.max_bytes = budget_mb * 1_000_000
        if storage not in ("memory", "temporary-file"):
            raise ValueError("unknown Inkling prefix storage")
        self.storage = storage
        self.file_bytes_written = 0
        self.file_fallbacks = 0
        self.entries = []
        self.router = None

    @property
    def nbytes(self):
        return sum(s.size for s in self.entries)

    @property
    def file_bytes(self):
        return sum(s.state.nbytes for s in self.entries if isinstance(s.state, FileCheckpoint))

    def match(self, ids):
        tokens = memoryview(array("I", ids))
        return max((s for s in self.entries if s.router == self.router
                    and len(s.tokens) < len(ids) and tokens[:len(s.tokens)] == memoryview(s.tokens)),
                   key=lambda s: len(s.tokens), default=None)

    def save(self, ids, end, state, previous):
        if (previous is not None and len(previous.tokens) >= MIN_CHECKPOINT_ADVANCE
                and end - len(previous.tokens) < MIN_CHECKPOINT_ADVANCE):
            return previous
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
        if self.storage == "temporary-file" and end >= 1024:
            try:
                saved = FileCheckpoint(state)
                self.file_bytes_written += saved.nbytes
            except (OSError, RuntimeError):
                # An unavailable scratch volume still permits an exact RAM checkpoint.
                self.file_fallbacks += 1
                saved = state.clone()
        else:
            saved = state.clone()
        snapshot = Snapshot(tokens, self.router, saved, size)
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
        try:
            state = hit.state.clone() if hit else m.make_cache()
        except (OSError, RuntimeError):
            if hit is not None and isinstance(hit.state, FileCheckpoint):
                self.entries.remove(hit)
            raise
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
