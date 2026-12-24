"""Small per-query accumulator for observed provider token metadata."""

from collections.abc import Mapping
from numbers import Integral


def new_usage() -> dict[str, int]:
    return {"llm_attempts": 0, "usage_calls": 0,
            "input_tokens": 0, "output_tokens": 0}


def record_attempt(usage: dict | None) -> None:
    if usage is not None:
        usage["llm_attempts"] += 1


def record_response(usage: dict | None, response) -> None:
    """Count only responses with two valid nonnegative provider token counts."""
    if usage is None:
        return
    try:
        metadata = getattr(response, "usage_metadata", None)
        if not isinstance(metadata, Mapping):
            return
        values = (metadata.get("input_tokens"), metadata.get("output_tokens"))
        if not all(isinstance(v, Integral) and not isinstance(v, bool) and v >= 0
                   for v in values):
            return
        usage["input_tokens"] += int(values[0])
        usage["output_tokens"] += int(values[1])
        usage["usage_calls"] += 1
    except Exception:
        # Observability must not make a successful model response fail.
        return


def usage_fields(usage: dict | None) -> dict:
    """Return partial observed sums, or None if token metadata is unavailable."""
    if usage is None:
        return dict(llm_attempts=None, usage_calls=None, input_tokens=None,
                    output_tokens=None, token_usage_complete=None)
    attempts = usage["llm_attempts"]
    observed = usage["usage_calls"]
    known = observed > 0 or attempts == 0
    return {
        "llm_attempts": attempts,
        "usage_calls": observed,
        "input_tokens": usage["input_tokens"] if known else None,
        "output_tokens": usage["output_tokens"] if known else None,
        "token_usage_complete": attempts == observed,
    }
