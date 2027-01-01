"""Keep calls that share the start of their prompt on the same provider cache.

A provider reuses a prompt prefix only on the machine that read it before. A key
given with each call raises the chance of reaching that machine. Each API has its
own field, so the caller names the key once for all the calls of a piece of work::

    with prompt_cache_key(uuid.uuid4().hex):
        ...  # every chat() in here, also in asyncio tasks and asyncio.to_thread

Use a random or internal identifier: the key is sent to the provider, so it must
hold no customer data. A provider without such a field ignores it.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator, Optional

# OpenRouter accepts 256 characters; OpenAI documents 64.
MAX_KEY_LENGTH = 64

_key: ContextVar[Optional[str]] = ContextVar("prompt_cache_key", default=None)


@contextmanager
def prompt_cache_key(key: Optional[str]) -> Iterator[None]:
    """Send ``key`` with every LLM call made inside the block. ``None`` sends none."""
    if key is not None and not 0 < len(key) <= MAX_KEY_LENGTH:
        raise ValueError(f"A prompt cache key has 1 to {MAX_KEY_LENGTH} characters")
    token = _key.set(key)
    try:
        yield
    finally:
        _key.reset(token)


def current_prompt_cache_key() -> Optional[str]:
    """The key of the enclosing block, if any."""
    return _key.get()
