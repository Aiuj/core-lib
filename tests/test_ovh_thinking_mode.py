"""OVH AI Endpoints thinking-mode handling in OpenAIProvider."""

import pytest
from unittest.mock import patch

from core_lib.llm.provider_registry import ProviderConfig
from core_lib.llm.providers.openai_provider import OpenAIProvider


def _provider(model: str, thinking, enabled: bool = False) -> OpenAIProvider:
    data = {"provider": "ovh", "model": model, "api_key": "sk-test"}
    if thinking is not None:
        data["thinking"] = thinking
    config = ProviderConfig.from_dict(data).to_llm_config()
    with patch.object(OpenAIProvider, "__init__", lambda self, *a, **k: None):
        p = OpenAIProvider.__new__(OpenAIProvider)
    p.config = config
    return p


def _apply(p, use_thinking):
    kwargs = {"messages": [{"role": "user", "content": "hi"}]}
    p._apply_thinking_mode(kwargs, use_thinking)
    return kwargs


@pytest.mark.parametrize("thinking, expected", [
    (False, "none"),
    ("off", "none"),
    ("low", "low"),
    ("medium", "medium"),
    ("high", "high"),
])
def test_olala_sends_reasoning_effort(thinking, expected):
    kwargs = _apply(_provider("Olala-v1.0-mini-7A1B", thinking), use_thinking=bool(thinking))
    assert kwargs["reasoning_effort"] == expected
    assert "extra_body" not in kwargs
    assert kwargs["messages"][0]["role"] == "user"  # no /no_think injected


def test_olala_thinking_on_defaults_to_medium():
    kwargs = _apply(_provider("Olala-v1.0-mini-7A1B", None), use_thinking=True)
    assert kwargs["reasoning_effort"] == "medium"


def test_other_ovh_models_keep_no_think_prefix():
    kwargs = _apply(_provider("Qwen3.5-9B", False), use_thinking=False)
    assert "reasoning_effort" not in kwargs
    assert "extra_body" not in kwargs
    assert kwargs["messages"][0] == {"role": "system", "content": "/no_think"}


def test_other_ovh_models_thinking_on_untouched():
    kwargs = _apply(_provider("Qwen3.5-9B", "low"), use_thinking=True)
    assert "reasoning_effort" not in kwargs
    assert kwargs["messages"] == [{"role": "user", "content": "hi"}]
