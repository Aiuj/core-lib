"""The prompt cache key reaches the providers that have a field for it."""

import asyncio
from unittest.mock import MagicMock

import pytest

from core_lib.llm import current_prompt_cache_key, prompt_cache_key
from core_lib.llm.providers.azure_openai_provider import AzureOpenAIConfig, AzureOpenAIProvider
from core_lib.llm.providers.mistral_provider import MistralConfig, MistralProvider
from core_lib.llm.providers.openai_provider import OpenAIConfig, OpenAIProvider


def _sent(provider):
    """The extra fields of one request."""
    message = MagicMock(content="ok", tool_calls=None)
    usage = MagicMock(prompt_tokens=1, completion_tokens=1, total_tokens=2)
    provider._client = MagicMock()
    provider._client.chat.completions.create.return_value = MagicMock(
        choices=[MagicMock(message=message, finish_reason="stop")], usage=usage
    )
    provider.chat(messages=[{"role": "user", "content": "Hello"}])
    return provider._client.chat.completions.create.call_args.kwargs.get("extra_body") or {}


def _openai(**config):
    return OpenAIProvider(OpenAIConfig(api_key="sk-test", model="some-model", **config))


@pytest.mark.parametrize("provider, fields", [
    (lambda: MistralProvider(MistralConfig(api_key="sk-test")), {"prompt_cache_key"}),
    (lambda: _openai(), {"prompt_cache_key"}),
    (lambda: _openai(base_url="https://openrouter.ai/api/v1"), {"session_id", "prompt_cache_key"}),
])
def test_the_key_is_sent(provider, fields):
    with prompt_cache_key("abc"):
        sent = _sent(provider())
    assert {name: sent.get(name) for name in fields} == dict.fromkeys(fields, "abc")


@pytest.mark.parametrize("provider", [
    lambda: _openai(base_url="http://127.0.0.1:8000/v1"),
    lambda: _openai(base_url="https://oai.endpoints.kepler.ai.cloud.ovh.net/v1"),
    lambda: _openai(base_url="https://api.deepinfra.com/v1/openai"),
    lambda: AzureOpenAIProvider(AzureOpenAIConfig(
        api_key="k", azure_endpoint="https://r.openai.azure.com", model="m")),
])
def test_an_endpoint_without_the_field_gets_the_same_request(provider):
    with prompt_cache_key("abc"):
        sent = _sent(provider())
    assert not {"prompt_cache_key", "session_id"} & set(sent)


def test_no_key_changes_nothing():
    assert "prompt_cache_key" not in _sent(MistralProvider(MistralConfig(api_key="sk-test")))


def test_other_extra_fields_are_kept():
    provider = MistralProvider(MistralConfig(api_key="sk-test", model="magistral-small"))
    with prompt_cache_key("abc"):
        sent = _sent(provider)
    assert sent["prompt_cache_key"] == "abc" and "reasoning_effort" in sent


def test_the_key_follows_tasks_and_threads_and_ends_with_the_block():
    async def work():
        with prompt_cache_key("abc"):
            return await asyncio.gather(
                asyncio.to_thread(current_prompt_cache_key),
                asyncio.create_task(asyncio.to_thread(current_prompt_cache_key)),
            )

    assert asyncio.run(work()) == ["abc", "abc"]
    assert current_prompt_cache_key() is None


@pytest.mark.parametrize("key", ["", "x" * 65])
def test_a_key_no_provider_accepts_is_refused(key):
    with pytest.raises(ValueError):
        with prompt_cache_key(key):
            pass
