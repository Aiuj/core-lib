"""Prompt-cache token counts are returned and logged for each provider."""

import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from openai.types.completion_usage import CompletionUsage, PromptTokensDetails

from core_lib.llm.cache_usage import cache_token_counts
from core_lib.llm.providers.google_genai_provider import GeminiConfig, GoogleGenAIProvider
from core_lib.llm.providers.openai_provider import OpenAIConfig, OpenAIProvider
from core_lib.llm.providers.openai_responses_provider import OpenAIResponsesProvider
from core_lib.tracing.service_usage import log_llm_usage


@pytest.mark.parametrize("usage,expected", [
    # OpenAI Chat Completions, OpenRouter
    ({"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 80, "cache_write_tokens": 0}},
     {"cached_tokens": 80, "cache_write_tokens": 0}),
    # vLLM reports reads only
    ({"prompt_tokens_details": {"cached_tokens": 64}}, {"cached_tokens": 64}),
    # OpenAI Responses
    (SimpleNamespace(input_tokens_details=SimpleNamespace(cached_tokens=4000, cache_write_tokens=7000)),
     {"cached_tokens": 4000, "cache_write_tokens": 7000}),
    # Gemini
    (SimpleNamespace(prompt_token_count=5000, cached_content_token_count=4096), {"cached_tokens": 4096}),
    # Not reported is not zero
    (SimpleNamespace(prompt_token_count=5000, cached_content_token_count=None), {}),
    ({"prompt_tokens": 100}, {}),
    ({"prompt_tokens_details": None}, {}),
    ({}, {}),
    (None, {}),
])
def test_counts_of_each_api(usage, expected):
    assert cache_token_counts(usage) == expected


def test_openai_chat_returns_and_logs_cached_tokens(monkeypatch):
    completion = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="hello", tool_calls=None), finish_reason="stop")],
        usage=CompletionUsage(
            prompt_tokens=2000, completion_tokens=10, total_tokens=2010,
            prompt_tokens_details=PromptTokensDetails(cached_tokens=1024, cache_write_tokens=512)),
    )
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_: completion)))
    # A bare module without langfuse's wrapper, so no request can leave the test.
    real_openai = sys.modules["openai"]
    stub = {name: getattr(real_openai, name) for name in dir(real_openai) if not name.startswith("_")}
    stub["OpenAI"] = lambda **_: client
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(**stub))
    with patch("core_lib.llm.providers.openai_provider.log_llm_usage") as log_usage:
        usage = OpenAIProvider(OpenAIConfig(api_key="sk-test", model="gpt-test")).chat(
            messages=[{"role": "user", "content": "hi"}])["usage"]

    assert usage["cached_tokens"] == 1024 and usage["cache_write_tokens"] == 512
    assert usage["prompt_tokens"] == 2000
    assert log_usage.call_args.kwargs["cached_tokens"] == 1024
    assert log_usage.call_args.kwargs["cache_write_tokens"] == 512


def test_openai_responses_usage_carries_cached_tokens():
    response = SimpleNamespace(usage=SimpleNamespace(
        input_tokens=2000, output_tokens=10, total_tokens=2010,
        input_tokens_details=SimpleNamespace(cached_tokens=1024)))
    usage = OpenAIResponsesProvider._extract_usage(None, response)
    assert usage == {"prompt_tokens": 2000, "completion_tokens": 10, "total_tokens": 2010, "cached_tokens": 1024}


def test_gemini_returns_and_logs_cached_tokens():
    with patch("google.genai.Client") as client_class, \
            patch("openinference.instrumentation.google_genai.GoogleGenAIInstrumentor"), \
            patch("core_lib.llm.providers.google_genai_provider.log_llm_usage") as log_usage:
        provider = GoogleGenAIProvider(GeminiConfig(api_key="test", model="gemini-3.8-flash"))
        part = SimpleNamespace(text="answer", thought=False)
        client_class.return_value.models.generate_content.return_value = SimpleNamespace(
            candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))], function_calls=None, parsed=None,
            usage_metadata=SimpleNamespace(prompt_token_count=5000, candidates_token_count=5,
                                           thoughts_token_count=None, total_token_count=5005,
                                           cached_content_token_count=4096))
        usage = provider.chat(messages=[{"role": "user", "content": "test"}])["usage"]
    assert usage["cached_tokens"] == 4096
    assert log_usage.call_args.kwargs["cached_tokens"] == 4096


@patch("core_lib.tracing.service_usage.logger")
def test_logged_event_uses_the_otel_names_and_omits_what_is_unknown(mock_logger):
    log_llm_usage("openai", "gpt-test", input_tokens=2000, output_tokens=10, cached_tokens=0)
    attrs = mock_logger.info.call_args[1]["extra"]["extra_attrs"]
    assert attrs["gen_ai.usage.cache_read.input_tokens"] == 0
    assert "gen_ai.usage.cache_creation.input_tokens" not in attrs
