"""Check the Inkling prefix cache on CPU: one chunk-aligned checkpoint per document, a
bounded replayed tail, the prompt's native prefill chunk partition, and the separate
resident and scratch-file budgets.

The cache imports the packed decoder, so this loads `mlx`; the model and cache states are
stubs for the policy tests. The file round trip uses native decoder state on MLX’s CPU stream.
"""
from array import array
import os
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime" / "mlx"))

import mlx.core as mx

import inkling_cache
from runtime_mlx.inkling.generate import _prefill_step

CHUNK = 256
TAIL = inkling_cache.TAIL_TOKENS


class Buf:
    def __init__(self, nbytes):
        self.nbytes = nbytes


class L18:
    """Enough of `L18State` for the cache's byte accounting."""

    def __init__(self, hidden):
        self.prompt_h_sum = Buf(hidden * 8)
        self.cached_prompt_e = None


class State:
    """Stand-in for `Inkling2Cache`: sizeable buffers, a clone, and the chunks it evaluated."""

    KV_BYTES = 64  # per prompt token, standing in for KV and conv state

    def __init__(self, pos=0, l18_state=None):
        self.pos = pos
        self.l18_state = l18_state
        self.chunks = []
        self._spec_recording = False

    def clone(self):
        clone = State(self.pos, self.l18_state)
        clone.chunks = list(self.chunks)
        return clone

    @property
    def state(self):
        return [Buf(self.KV_BYTES * self.pos)]


class TensorState(State):
    """A state whose retained buffers are real MLX arrays, so file snapshots round-trip."""

    def __init__(self, pos=0, l18_state=None):
        super().__init__(pos, l18_state)
        self.kv = mx.zeros(State.KV_BYTES * pos, dtype=mx.uint8)

    @property
    def state(self):
        return [self.kv]

    def clone(self):
        clone = TensorState(self.pos, self.l18_state)
        clone.chunks = list(self.chunks)
        clone.kv = mx.array(self.kv)
        return clone


class Model:
    def __init__(self, l18=False):
        self.l18 = l18

    def make_cache(self):
        return State(0, L18(64) if self.l18 else None)


MODEL = Model()


def fake_prefill(m, ids, state, *, ordered, prefill_chunk, pos0=0, output_head=True, tap_visits=()):
    """Record each chunk the real `_prefill` would evaluate, then advance the cache."""
    step = _prefill_step(len(ids), prefill_chunk)
    for at in range(0, len(ids), step):
        state.chunks.append((pos0 + at, min(step, len(ids) - at)))
    state.pos = pos0 + len(ids)
    return None, state, None, pos0


def anchor_of(n, chunk=CHUNK):
    """The checkpoint the cache keeps for a prompt of `n` tokens."""
    end = n - 1
    return ((end - TAIL) // chunk) * chunk if end >= 512 else end


def document(n, base=0):
    return [base + i for i in range(1, n + 1)]


def new_cache(budget_mb=16, model=MODEL, router=None):
    cache = inkling_cache.InklingPrefixCache(model, budget_mb)
    cache.router = router
    return cache


def run(cache, ids, model=MODEL):
    out, state, _, _, reused = cache.prefill(model, ids, ordered=True, prefill_chunk=CHUNK)
    assert out is None
    return reused, state


def fresh_chunks(ids):
    state = State()
    fake_prefill(MODEL, ids, state, ordered=True, prefill_chunk=CHUNK)
    return state.chunks


def check_cover(state, total):
    """Every prompt token evaluated once, in order, with no gap or repeat."""
    pos = 0
    for at, length in state.chunks:
        assert at == pos, (at, pos, state.chunks)
        pos += length
    assert pos == total, (pos, total)


def check_one_checkpoint_per_document():
    ids = document(1156)
    anchor = anchor_of(len(ids))
    cache = new_cache()
    reused, state = run(cache, ids)
    assert reused == 0
    assert [len(s.tokens) for s in cache.entries] == [anchor], cache.entries
    assert cache.entries[0].tokens == array("I", ids[:anchor])
    check_cover(state, len(ids))

    before = cache.nbytes
    reused, state = run(cache, ids)
    tail = len(ids) - 1 - reused
    assert reused == anchor, reused
    assert TAIL <= tail <= TAIL + CHUNK, tail
    assert state.chunks == fresh_chunks(ids), (state.chunks, fresh_chunks(ids))
    assert [len(s.tokens) for s in cache.entries] == [anchor], cache.entries
    assert cache.nbytes == before, "a retry must not retain a second copy"

    # An appended turn lands on the same boundary, so it adds no copy either.
    longer = ids + [70_000, 70_001]
    reused, state = run(cache, longer)
    assert reused == anchor, reused
    assert [len(s.tokens) for s in cache.entries] == [anchor], cache.entries
    assert state.chunks == fresh_chunks(longer), (state.chunks, fresh_chunks(longer))
    return anchor


def check_edited_tail_reuses_the_anchor(anchor):
    ids = document(1156)
    cache = new_cache()
    run(cache, ids)
    edited = ids[:anchor] + list(range(90_000, 90_100))
    reused, state = run(cache, edited)
    assert reused == anchor, reused
    assert state.chunks == fresh_chunks(edited), (state.chunks, fresh_chunks(edited))
    assert [len(s.tokens) for s in cache.entries] == [anchor], cache.entries


def check_short_prompt_keeps_the_exact_end():
    ids = document(300, 20_000)
    cache = new_cache()
    run(cache, ids)
    assert [len(s.tokens) for s in cache.entries] == [len(ids) - 1], cache.entries
    reused, state = run(cache, ids)
    assert reused == len(ids) - 1, reused
    check_cover(state, len(ids))
    assert [len(s.tokens) for s in cache.entries] == [len(ids) - 1], cache.entries


def check_exact_tokens_and_router():
    ids = document(800, 40_000)
    cache = new_cache(router="flash")
    run(cache, ids)
    anchor = anchor_of(len(ids))
    assert cache.match(ids + [7]).tokens == array("I", ids[:anchor])
    assert cache.match(ids[:anchor]) is None, "a same-length prefix is not a hit"
    assert cache.match(ids[:anchor // 2] + [999] + ids[anchor // 2 + 1:]) is None
    cache.router = "packed"
    assert cache.match(ids + [7]) is None, "router mode must match exactly"
    reused, _ = run(cache, ids)
    assert reused == 0
    cache.router = "flash"
    assert len(cache.entries) == 2, [s.router for s in cache.entries]


def check_bounded_retention():
    cache = new_cache(budget_mb=16)
    docs = [document(800, 60_000 * i) for i in range(6)]
    for ids in docs:
        run(cache, ids)
    assert len(cache.entries) == 4, [len(s.tokens) for s in cache.entries]
    assert cache.nbytes <= cache.max_bytes
    assert run(cache, docs[0])[0] == 0, "the oldest document is evicted"
    assert run(cache, docs[5])[0] == anchor_of(len(docs[5])), "the newest document still hits"

    small = new_cache(budget_mb=0.1)  # one 800-token checkpoint is 34816 bytes here
    for ids in docs[:4]:
        run(small, ids)
    assert small.nbytes <= small.max_bytes, (small.nbytes, small.max_bytes)
    assert len(small.entries) == 2, [s.size for s in small.entries]


def check_size_counts_tokens_and_l18():
    ids = document(600, 80_000)
    anchor = anchor_of(len(ids))
    cache = new_cache()
    run(cache, ids)
    assert cache.entries[0].size == State.KV_BYTES * anchor + anchor * 4, cache.entries[0].size

    l18_model = Model(l18=True)
    l18_cache = new_cache(model=l18_model)
    run(l18_cache, ids, model=l18_model)
    assert l18_cache.entries[0].size == anchor * (State.KV_BYTES + 4) + 64 * 8


def check_advanced_anchor():
    cache = new_cache()
    run(cache, document(1156))
    old_end = len(cache.entries[0].tokens)
    reused, state = run(cache, document(1456))
    assert reused == old_end and len(cache.entries[0].tokens) == old_end
    assert state.chunks == fresh_chunks(document(1456))
    reused, _ = run(cache, document(1700))
    assert reused == old_end
    assert len(cache.entries) == 1 and len(cache.entries[0].tokens) > old_end


def check_two_documents_share_the_disk_tier():
    """Two unrelated equal-length documents stay warm inside a small resident budget."""
    docs = [document(1030, 0), document(1030, 5_000)]
    cache = inkling_cache.InklingPrefixCache(MODEL, 0.02, "temporary-file", 0.2)
    snaps = [cache.save(ids, 1024, TensorState(1024), None) for ids in docs]
    assert all(isinstance(s.state, inkling_cache.FileCheckpoint) for s in snaps), snaps
    assert [s.resident for s in snaps] == [4096, 4096], [s.resident for s in snaps]
    assert [s.size for s in snaps] == [65536 + 4096, 65536 + 4096], [s.size for s in snaps]
    assert cache.resident_bytes == 8192 <= cache.max_bytes
    assert cache.nbytes == 139264
    assert cache.file_bytes == cache.file_bytes_written == sum(s.state.nbytes for s in snaps)
    assert cache.file_bytes <= cache.file_max_bytes
    assert cache.match(docs[0] + [1]) is snaps[0] and cache.match(docs[1] + [1]) is snaps[1]
    assert min(s.size for s in snaps) > cache.max_bytes, "the resident budget alone holds neither"
    legacy = inkling_cache.InklingPrefixCache(MODEL, 0.02, "temporary-file")
    assert legacy.save(docs[0], 1024, TensorState(1024), None) is None
    assert legacy.entries == [] and legacy.file_bytes_written == 0, "one budget still governs"
    legacy = inkling_cache.InklingPrefixCache(MODEL, 0.1, "temporary-file")
    a, b = (legacy.save(ids, 1024, TensorState(1024), None) for ids in docs)
    assert a.state.file.closed and legacy.entries == [b]
    assert legacy.nbytes == 69632 <= legacy.max_bytes and legacy.resident_bytes == 4096
    assert legacy.match(docs[0]) is None and legacy.match(docs[1]) is b
    print("PASS two equal-length documents fit the file tier under a tiny resident cap")


def check_disk_failure_never_grows_ram():
    cache = inkling_cache.InklingPrefixCache(MODEL, 0.02, "temporary-file", 0.2)
    snap = cache.save(document(1030), 1024, TensorState(1024), None)
    held = cache.file_bytes, cache.nbytes
    with patch.object(inkling_cache, "TemporaryFile", side_effect=OSError("No space left on device")):
        assert cache.save(document(1030, 5_000), 1024, TensorState(1024), None) is None
        assert cache.save(document(2000), 1792, TensorState(1792), snap) is None
    assert cache.file_failures == 2 and cache.file_fallbacks == 0
    assert cache.entries == [snap] and (cache.file_bytes, cache.nbytes) == held
    assert snap.state.clone().pos == 1024, "the previous checkpoint still restores"
    print("PASS a failed file write keeps the previous entry and adds no RAM snapshot")


def check_quotas_bound_each_tier():
    too_small = inkling_cache.InklingPrefixCache(MODEL, 0.02, "temporary-file", 0.05)
    assert too_small.save(document(1030), 1024, TensorState(1024), None) is None
    assert too_small.entries == [] and too_small.file_bytes == too_small.file_bytes_written == 0 and too_small.file_failures == 0
    for resident_mb, disk_mb in [(0.02, 0.10), (0.006, 0.20)]:
        cache = inkling_cache.InklingPrefixCache(MODEL, resident_mb, "temporary-file", disk_mb)
        docs = [document(1030, prefix) for prefix in (0, 5000)]
        a, b = (cache.save(ids, 1024, TensorState(1024), None) for ids in docs)
        assert a.state.file.closed and cache.entries == [b]
        assert cache.match(docs[0]) is None and cache.match(docs[1]) is b
        assert cache.resident_bytes <= cache.max_bytes and cache.file_bytes <= cache.file_max_bytes
    short = inkling_cache.InklingPrefixCache(MODEL, 0.02, "temporary-file", 0.2)
    snap = short.save(document(200), 199, TensorState(199), None)
    assert not isinstance(snap.state, inkling_cache.FileCheckpoint)
    assert snap.resident == snap.size == 68 * 199, (snap.resident, snap.size)
    assert short.nbytes == snap.size and short.file_bytes == 0
    assert inkling_cache.InklingPrefixCache(MODEL, 0.01, "temporary-file", 0.2).save(
        document(200), 199, TensorState(199), None) is None
    for kwargs in (dict(budget_mb=-1), dict(budget_mb=16, disk_mb=0), dict(budget_mb=16, disk_mb=8),
                   dict(budget_mb=16, storage="bogus")):
        try:
            inkling_cache.InklingPrefixCache(MODEL, **kwargs)
        except ValueError:
            continue
        raise AssertionError(f"unvalidated {kwargs}")
    inkling_cache.InklingPrefixCache(MODEL, 16, "temporary-file", 8)
    print("PASS short snapshots stay resident, both quotas bound, and bad limits are refused")


def check_retired_files_are_released():
    cache = inkling_cache.InklingPrefixCache(MODEL, 1, "temporary-file", 1)
    snaps = [cache.save(document(1030, 10_000 * i), 1024, TensorState(1024), None) for i in range(5)]
    assert [s.state.file.closed for s in snaps] == [True, False, False, False, False], snaps
    assert len(cache.entries) == 4 and cache.file_bytes == sum(s.state.nbytes for s in cache.entries)
    replacement = cache.save(document(2000), 1792, TensorState(1792), snaps[1])
    assert snaps[1].state.file.closed and not replacement.state.file.closed
    assert replacement in cache.entries and snaps[1] not in cache.entries and len(cache.entries) == 4
    print("PASS evicted and replaced scratch files close and leave the live count truthful")


def check_failed_restore_is_dropped():
    cache = inkling_cache.InklingPrefixCache(MODEL, 0.02, "temporary-file", 0.2)
    ids = document(1030)
    cache.save(ids, 1024, TensorState(1024), None).state.close()
    try:
        cache.prefill(MODEL, ids, ordered=True, prefill_chunk=CHUNK)
    except (OSError, RuntimeError, ValueError):
        pass
    else:
        raise AssertionError("a released scratch file must not restore")
    assert cache.restore_failures == 1 and cache.entries == [] and cache.file_bytes == 0
    print("PASS a released scratch file drops its entry and is counted")


def test_tiered_storage():
    check_two_documents_share_the_disk_tier()
    check_disk_failure_never_grows_ram()
    check_quotas_bound_each_tier()
    check_retired_files_are_released()
    check_failed_restore_is_dropped()


def test_file_checkpoint():
    import mlx.core as mx
    from runtime_mlx.inkling.model import Inkling2Cache
    from runtime_mlx.inkling.split import L18State

    with mx.stream(mx.cpu):
        state = Inkling2Cache(SimpleNamespace(total_visits=2, use_fast_metal=True))
        state.kv_u8[0] = mx.arange(32, dtype=mx.uint8).reshape(1, 1, 8, 4)
        state.kv_q4_sc[0] = mx.array([0.5, 1.25], dtype=mx.float16)
        state.kv_f16[1] = mx.arange(12, dtype=mx.float16)
        state.conv_states[1][2] = mx.array([0.125, -3.75])
        state.seq_len = 1030
        state.kv_len = [8, 12]
        state.router_mode = "he"
        state.l18_state = L18State(4)
        state.l18_state.prompt_h_sum[:] = [1, 2, 3, 4]
        state.l18_state.prompt_h_count = 7
        cache = inkling_cache.InklingPrefixCache(MODEL, 8, "temporary-file")
        snap = cache.save(document(1030), 1024, state, None)
        assert 0 < cache.file_bytes == cache.file_bytes_written and cache.file_fallbacks == 0
        assert os.fstat(snap.state.file.fileno()).st_nlink == 0
        a, b = snap.state.clone(), snap.state.clone()
        for original, restored in zip(state.state, a.state, strict=True):
            assert original.dtype == restored.dtype and original.shape == restored.shape
            assert mx.array_equal(original, restored).item()
        # The live decoder may advance immediately after the synchronous file write.
        state.kv_u8[0][0, 0, 0, 0] = 17
        state.kv_len[0] = 3
        state.l18_state.prompt_h_sum[0] = 42
        a.kv_u8[0][0, 0, 0, 0] = 255
        a.kv_len[0] = 0
        a.l18_state.prompt_h_sum[0] = 99
        # Both a previously restored branch and a new restore must still see the saved state.
        for branch in (b, snap.state.clone()):
            assert branch.kv_u8[0][0, 0, 0, 0].item() == 0 and branch.kv_len == [8, 12]
            assert branch.seq_len == 1030 and branch.router_mode == "he"
            assert branch.l18_state.prompt_h_sum.tolist() == [1, 2, 3, 4] and branch.l18_state.prompt_h_count == 7
        with patch.object(inkling_cache, "TemporaryFile", side_effect=OSError("volume full")):
            fallback = cache.save(document(2000), 1792, state, snap)
        assert cache.file_bytes == 0 and cache.file_fallbacks == 1
        assert fallback.state.clone().router_mode == "he"
        print("PASS exact native KV, convolution and L18 reloads, anonymous file, independent retries and RAM fallback")


@patch.object(inkling_cache, "_prefill", fake_prefill)
def test_cache_contract():
    check_advanced_anchor()
    anchor = check_one_checkpoint_per_document()
    print(f"PASS one checkpoint per document at token {anchor}, bounded tail replay")
    check_edited_tail_reuses_the_anchor(anchor)
    print("PASS edited tail reuses the anchor and keeps one checkpoint")
    check_short_prompt_keeps_the_exact_end()
    print("PASS short prompts keep an exact retry checkpoint")
    check_exact_tokens_and_router()
    print("PASS exact token prefix and router mode both gate a hit")
    check_bounded_retention()
    print("PASS retention stays bounded by four entries and the byte budget")
    check_size_counts_tokens_and_l18()
    print("PASS checkpoint size counts KV, token ids and L18 state")


if __name__ == "__main__":
    test_cache_contract()
    test_tiered_storage()
    test_file_checkpoint()
