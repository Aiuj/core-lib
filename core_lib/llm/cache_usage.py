"""Prompt-cache token counts, under the same names for every provider."""

from typing import Any, Dict

# Where each API reports them. Cached and written tokens are part of the input
# token count, not added to it.
_DETAILS_KEYS = ("prompt_tokens_details", "input_tokens_details")
_GEMINI_CACHED_KEY = "cached_content_token_count"


def _get(source: Any, key: str) -> Any:
    if isinstance(source, dict):
        return source.get(key)
    return getattr(source, key, None)


def _is_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def cache_token_counts(usage: Any) -> Dict[str, int]:
    """Return ``cached_tokens`` and ``cache_write_tokens`` from a usage object.

    Reads OpenAI Chat Completions and Responses, OpenRouter, vLLM and Gemini
    usage, as an SDK object or a dict. A count the provider does not report is
    left out: "not reported" is not the same as "nothing was cached". vLLM
    reports cached tokens only with ``--enable-prompt-tokens-details``.
    """
    counts: Dict[str, int] = {}
    for details_key in _DETAILS_KEYS:
        details = _get(usage, details_key)
        if details is None:
            continue
        for name in ("cached_tokens", "cache_write_tokens"):
            value = _get(details, name)
            if name not in counts and _is_count(value):
                counts[name] = value
    if "cached_tokens" not in counts:
        value = _get(usage, _GEMINI_CACHED_KEY)
        if _is_count(value):
            counts["cached_tokens"] = value
    return counts
