"""Serial generation shared by Pi and the assembly transport."""
from runtime_mlx.inkling.generate import stream_serial


def stream_with_answer_budget(model, ids, *, max_tokens, max_thinking_tokens=None, **options):
    """Leave room to close the thinking channel and emit the requested answer."""
    reserve = min(64, max(4, max_tokens // 16))
    budget = max(0, max_tokens - reserve)
    if max_thinking_tokens is not None:
        budget = min(budget, max_thinking_tokens)
    return stream_serial(model, ids, max_tokens=max_tokens, max_thinking_tokens=budget, **options)
