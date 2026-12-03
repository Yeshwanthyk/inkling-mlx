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

    def close(self):
        """Release the scratch file. macOS frees its bytes when the last handle closes."""
        self.file.close()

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
    # Bytes this entry holds in RAM: all of it for a RAM snapshot, but only the token ids
    # and L18 state for a file snapshot, whose decoder tensors live in the scratch file.
    resident: int


class InklingPrefixCache:
    """Keep one reusable checkpoint per document and router, ordered by last use.

    The checkpoint sits on a prefill chunk boundary just before the editable tail, so it
    never splits the prompt's native chunk partition. Because that boundary is aligned,
    the retained state is a function of the token prefix alone: a retry can replay the
    short tail. Short turns reuse that checkpoint. Once the prefix advances by 512 tokens,
    the new checkpoint replaces its ancestor. `disk_mb` gives file checkpoints their own
    budget, so `budget_mb` then bounds only the state that stays in RAM.
    """

    def __init__(self, model, budget_mb, storage="memory", disk_mb=None):
        if storage not in ("memory", "temporary-file"):
            raise ValueError("unknown Inkling prefix storage")
        if budget_mb < 0 or (disk_mb is not None and disk_mb <= 0):
            raise ValueError("invalid Inkling prefix budget")
        if disk_mb is not None and storage != "temporary-file":
            raise ValueError("an Inkling file budget requires temporary-file storage")
        self.model = model
        self.max_bytes = budget_mb * 1_000_000
        # Without a file budget, `max_bytes` bounds every snapshot's logical size as it
        # always has. With one, it bounds only resident state: token ids, L18 arrays and
        # RAM snapshots, while `file_max_bytes` bounds the retained scratch files.
        self.file_max_bytes = None if disk_mb is None else disk_mb * 1_000_000
        self.storage = storage
        self.file_bytes_written = 0
        self.file_fallbacks = 0
        self.file_failures = 0
        self.restore_failures = 0
        self.entries = []
        self.router = None

    @property
    def nbytes(self):
        """Logical bytes retained across all checkpoints, including file-backed tensors."""
        return sum(s.size for s in self.entries)

    @property
    def resident_bytes(self):
        """Token, L18 and in-memory tensor payloads retained between requests."""
        return sum(s.resident for s in self.entries)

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
        meta = len(tokens) * tokens.itemsize
        tensors = sum(a.nbytes for a in state.state)
        if state.l18_state is not None:
            meta += state.l18_state.prompt_h_sum.nbytes
            if state.l18_state.cached_prompt_e is not None:
                meta += state.l18_state.cached_prompt_e.nbytes
        size = tensors + meta
        to_file = self.storage == "temporary-file" and end >= 1024
        separate_limits = self.file_max_bytes is not None
        if (meta if separate_limits and to_file else size) > self.max_bytes:
            return None
        if separate_limits and to_file and tensors > self.file_max_bytes:
            return None
        if to_file:
            try:
                saved = FileCheckpoint(state)
                self.file_bytes_written += saved.nbytes
            except (OSError, RuntimeError):
                if self.file_max_bytes is not None:
                    # A separate file budget never grows into RAM to hide a failed write.
                    self.file_failures += 1
                    return None
                # An unavailable scratch volume still permits an exact RAM checkpoint.
                self.file_fallbacks += 1
                saved = state.clone()
        else:
            saved = state.clone()
        resident = meta if isinstance(saved, FileCheckpoint) else size
        files = saved.nbytes if isinstance(saved, FileCheckpoint) else 0
        if resident > self.max_bytes or (self.file_max_bytes is not None and files > self.file_max_bytes):
            # This candidate can never be retained, so the previous checkpoint stays useful.
            if isinstance(saved, FileCheckpoint):
                saved.close()
            return None
        # Publish only once the candidate is valid. Evict least-recently used entries and
        # replace the ancestor this longer snapshot extends, keeping unrelated branches.
        kept = [s for s in self.entries if s is not previous]
        retired = [s for s in self.entries if s is previous]
        # The original single quota charges file-backed tensors at their logical size.
        used = resident + sum(s.resident for s in kept) if separate_limits else size + sum(s.size for s in kept)
        on_disk = files + sum(s.state.nbytes for s in kept if isinstance(s.state, FileCheckpoint))
        while kept and (len(kept) >= 4 or used > self.max_bytes
                        or (self.file_max_bytes is not None and on_disk > self.file_max_bytes)):
            dropped = kept.pop(0)
            retired.append(dropped)
            used -= dropped.resident if separate_limits else dropped.size
            if isinstance(dropped.state, FileCheckpoint):
                on_disk -= dropped.state.nbytes
        for entry in retired:
            if isinstance(entry.state, FileCheckpoint):
                entry.state.close()
        snapshot = Snapshot(tokens, self.router, saved, size, resident)
        self.entries = kept + [snapshot]
        return snapshot

    def prefill(self, m, prompt_ids, *, ordered, prefill_chunk, tap_visits=(), drafter=None):
        if m is not self.model or tap_visits or drafter is not None:
            raise ValueError("Inkling checkpoints belong to one serial model")
        ids = list(prompt_ids)
        hit = self.match(ids)
        reused = 0
        if hit is None:
            state = m.make_cache()
        else:
            try:
                state = hit.state.clone()
            except (OSError, RuntimeError, ValueError):
                self.restore_failures += 1
                self.entries.remove(hit)
                if isinstance(hit.state, FileCheckpoint):
                    hit.state.close()
                raise
            self.entries.remove(hit)
            self.entries.append(hit)
            reused = len(hit.tokens)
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
