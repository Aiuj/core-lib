"""OpenAI-compatible provider using the official OpenAI SDK with Langfuse.

Supports:
- OpenAI (standard)
- Azure OpenAI (via AzureOpenAI client)
- OpenAI-compatible endpoints (Ollama, LiteLLM, vLLM) via base_url

Features:
- Structured output via response_format (Pydantic schema supported)
- Tool calling (OpenAI function tool schema)
- Optional "grounding" equivalent using OpenAI file search / web search tools when requested

Tracing:
Uses Langfuse's drop-in OpenAI wrapper for full observability.
Docs: https://langfuse.com/integrations/model-providers/openai-py
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Type, Union
import time
import uuid

from pydantic import BaseModel

from .base import BaseProvider, normalize_tool_calls, parse_text_tool_calls
from ..llm_config import LLMConfig
from dataclasses import dataclass
from typing import Optional
from core_lib import get_module_logger
from core_lib.api_utils.wake_on_lan import WakeOnLanStrategy
from core_lib.llm.provider_health import classify_error
from core_lib.llm.cache_usage import cache_token_counts
from core_lib.llm.prompt_cache import current_prompt_cache_key
from core_lib.tracing.tracing import add_trace_metadata
from core_lib.tracing.service_usage import log_llm_usage
from core_lib.tracing.payload_capture import capture_llm_payload

logger = get_module_logger()

try:
    # Prefer Langfuse drop-in wrapper so chat/completions are traced.
    from langfuse.openai import OpenAI, AzureOpenAI  # type: ignore
except Exception:
    # Safe fallback when Langfuse wrapper is unavailable.
    from openai import OpenAI, AzureOpenAI  # type: ignore



@dataclass
class OpenAIConfig(LLMConfig):
    api_key: Union[str, Callable[[], str]]
    base_url: Optional[str] = None
    organization: Optional[str] = None
    project: Optional[str] = None
    azure_endpoint: Optional[str] = None
    azure_api_version: Optional[str] = None
    thinking_budget: Optional[int] = None
    thinking_config: Optional[Dict[str, Any]] = None
    timeout: int = 60
    wake_on_lan: Optional[Dict[str, Any]] = None
    # Sent as ``stop``; the output ends before the first match (per call,
    # set by FallbackLLMClient.chat(stop_sequences=...)).
    stop_sequences: Optional[Tuple[str, ...]] = None

    def __init__(
        self,
        api_key: Union[str, Callable[[], str]],
        model: str = "gpt-5.2-preview",
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        thinking_enabled: bool = False,
        thinking_budget: Optional[int] = None,
        thinking_config: Optional[Dict[str, Any]] = None,
        base_url: Optional[str] = None,
        organization: Optional[str] = None,
        project: Optional[str] = None,
        azure_endpoint: Optional[str] = None,
        azure_api_version: Optional[str] = None,
        timeout: int = 60,
        wake_on_lan: Optional[Dict[str, Any]] = None,
        payload_capture: Optional[bool] = None,
        stop_sequences: Optional[Sequence[str]] = None,
    ):
        super().__init__("openai", model, temperature, max_tokens, thinking_enabled, payload_capture)
        self.stop_sequences = tuple(stop_sequences) if stop_sequences else None
        self.api_key = api_key
        self.thinking_budget = thinking_budget
        self.thinking_config = thinking_config or {}
        self.base_url = base_url
        self.organization = organization
        self.project = project
        self.azure_endpoint = azure_endpoint
        self.azure_api_version = azure_api_version
        self.timeout = timeout
        self.wake_on_lan = wake_on_lan

    @property
    def is_alibaba(self) -> bool:
        """True when base_url points to an Alibaba DashScope endpoint."""
        return bool(
            self.base_url and (
                "dashscope" in self.base_url.lower()
                or "aliyun" in self.base_url.lower()
                or "alibaba" in self.base_url.lower()
            )
        )

    @property
    def is_openrouter(self) -> bool:
        """True when base_url points to the OpenRouter endpoint."""
        return bool(self.base_url and "openrouter.ai" in self.base_url.lower())

    @property
    def is_deepinfra(self) -> bool:
        """True when targeting DeepInfra's OpenAI-compatible endpoint."""
        return bool(self.base_url and "deepinfra.com" in self.base_url.lower())

    @property
    def is_ovh(self) -> bool:
        """True when base_url points to an OVHcloud AI Endpoints endpoint."""
        return bool(self.base_url and "ovh.net" in self.base_url.lower())

    @property
    def is_local_compatible(self) -> bool:
        """True when base_url points to a self-hosted OpenAI-compatible server
        (e.g. vLLM, LM Studio) that is NOT a known cloud provider."""
        return bool(
            self.base_url
            and not self.is_alibaba
            and not self.is_openrouter
            and not self.is_deepinfra
            and not self.is_ovh
            and "openai.com" not in self.base_url.lower()
        )

    def _thinking_explicitly_disabled(self) -> bool:
        """Return True when the YAML config explicitly opts out of thinking mode."""
        cfg = self.thinking_config or {}
        if not cfg:
            return False
        # Check enabled flag
        if "enabled" in cfg and not cfg["enabled"]:
            return True
        # Check level keyword
        level = str(cfg.get("level", "")).lower().strip()
        if level in {"off", "none", "disabled", "disable", "0", "false"}:
            return True
        return False

    def _supports_chat_template_kwargs(self) -> bool:
        """Return True when model family is known to accept chat_template kwargs.

        Some OpenAI-compatible servers (notably vLLM with Mistral tokenizers)
        reject requests containing chat-template controls with a 400 error.
        We therefore only send chat_template kwargs for known model families
        that commonly expose an ``enable_thinking`` template flag.
        """
        model = (self.model or "").lower()
        return any(token in model for token in ("qwen", "deepseek", "qwq", "granite-4.2"))

    @classmethod
    def from_env(cls) -> "OpenAIConfig":
        import os

        def getenv(*names: str, default: Optional[str] = None) -> Optional[str]:
            for n in names:
                v = os.getenv(n)
                if v is not None:
                    return v
            return default

        azure_endpoint = getenv("AZURE_OPENAI_ENDPOINT")
        api_key = getenv("AZURE_OPENAI_API_KEY", "OPENAI_API_KEY", default="") or ""
        model = getenv("AZURE_OPENAI_DEPLOYMENT", "OPENAI_MODEL", default="gpt-5.2-preview") or "gpt-5.2-preview"
        temperature = float(getenv("OPENAI_TEMPERATURE", default="0.7") or 0.7)
        max_tokens_env = getenv("OPENAI_MAX_TOKENS")
        max_tokens = int(max_tokens_env) if max_tokens_env else None
        base_url = getenv("OPENAI_BASE_URL")
        organization = getenv("OPENAI_ORG", "OPENAI_ORGANIZATION")
        project = getenv("OPENAI_PROJECT")
        azure_api_version = getenv("AZURE_OPENAI_API_VERSION", default="2024-08-01-preview")

        return cls(
            api_key=api_key,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            base_url=base_url,
            organization=organization,
            project=project,
            azure_endpoint=azure_endpoint,
            azure_api_version=azure_api_version,
        )

class OpenAIProvider(BaseProvider):
    """Provider implementation for OpenAI-compatible APIs."""

    @staticmethod
    def _client_classes():
        """Resolve client classes while honoring lightweight test doubles.

        Langfuse's drop-in classes are imported at module load time for normal
        tracing. Tests and embedders may replace the ``openai`` module before
        constructing a provider, so use that replacement when it is a simple
        injected namespace.
        """
        import sys
        import types

        current_openai = sys.modules.get("openai")
        if isinstance(current_openai, types.SimpleNamespace):
            injected_openai = getattr(current_openai, "OpenAI", None)
            injected_azure = getattr(current_openai, "AzureOpenAI", None)
            if injected_openai is not None and injected_azure is not None:
                return injected_openai, injected_azure
        return OpenAI, AzureOpenAI

    def __init__(self, config: OpenAIConfig) -> None:  # type: ignore[override]
        super().__init__(config)
        # Narrow the config type so type checkers can see OpenAI-specific fields.
        self.config: OpenAIConfig = config

        openai_client_class, azure_client_class = self._client_classes()

        # Instantiate client based on mode using the configured OpenAI client.
        if config.azure_endpoint:
            self._client = azure_client_class(
                api_key=config.api_key,
                azure_endpoint=config.azure_endpoint,
                api_version=config.azure_api_version,
            )
        else:
            kwargs: Dict[str, Any] = {
                "api_key": config.api_key,
                # Disable SDK-level retries — FallbackLLMClient handles failover.
                # Without this the SDK retries up to 2× internally, tripling the
                # wall-clock time before the fallback chain can try the next provider.
                "max_retries": 0,
            }
            if config.base_url:
                kwargs["base_url"] = config.base_url
            if config.organization:
                kwargs["organization"] = config.organization
            if config.project:
                kwargs["project"] = config.project
            self._client = openai_client_class(**kwargs)

        self._wake_on_lan = WakeOnLanStrategy(self.config.wake_on_lan)

    @staticmethod
    def _normalize_messages_for_tool_ids(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Return OpenAI chat messages with valid tool call IDs.

        Some OpenAI-compatible backends return assistant tool calls without IDs,
        but strict backends require every later ``role=tool`` message to include
        a non-empty ``tool_call_id`` matching an assistant tool call. Normalize
        defensively here so every core-lib caller gets a valid provider payload.
        """
        normalized_messages: List[Dict[str, Any]] = []
        pending_tool_call_ids: List[str] = []

        for message in messages or []:
            if not isinstance(message, dict):
                normalized_messages.append(message)
                continue

            msg = dict(message)
            role = msg.get("role")

            if role == "assistant" and msg.get("tool_calls"):
                tool_calls = normalize_tool_calls(msg.get("tool_calls") or [])
                msg["tool_calls"] = tool_calls
                pending_tool_call_ids.extend(
                    str(tc.get("id") or "").strip()
                    for tc in tool_calls
                    if str(tc.get("id") or "").strip()
                )

            elif role == "tool":
                tool_call_id = str(msg.get("tool_call_id") or "").strip()
                if not tool_call_id:
                    tool_call_id = (
                        pending_tool_call_ids.pop(0)
                        if pending_tool_call_ids
                        else f"call_{uuid.uuid4().hex[:24]}"
                    )
                    msg["tool_call_id"] = tool_call_id
                elif tool_call_id in pending_tool_call_ids:
                    pending_tool_call_ids.remove(tool_call_id)

            normalized_messages.append(msg)

        return normalized_messages

    def is_in_warmup(self) -> bool:
        """Return True while a non-blocking WoL warmup window is active."""
        base_url = self.config.base_url or self.config.azure_endpoint or ""
        return self._wake_on_lan.is_in_warmup(base_url)

    def _is_connection_or_timeout_error(self, error: Exception) -> bool:
        """Return True when the error indicates the host may be sleeping/unreachable."""
        import openai as _openai
        sdk_types = tuple(
            error_type
            for error_type in (
                getattr(_openai, "APITimeoutError", None),
                getattr(_openai, "APIConnectionError", None),
            )
            if isinstance(error_type, type)
        )
        if sdk_types and isinstance(error, sdk_types):
            return True
        error_str = str(error).lower()
        indicators = (
            "connection refused",
            "failed to connect",
            "could not connect",
            "network is unreachable",
            "timed out",
            "timeout",
            "name or service not known",
            "nodename nor servname",
        )
        return any(token in error_str for token in indicators)

    def _is_response_format_unsupported_error(self, error: Exception) -> bool:
        """Return True when the provider rejected a json_schema response_format
        as an unsupported feature for this specific model (as opposed to a
        malformed schema or an unrelated request error).

        Seen on DeepInfra as a 405 for some models (e.g. ibm-granite/granite-4.2-8b):
        'json_schema response format is not supported for model: ...'.
        """
        status_code = getattr(error, "status_code", None)
        error_str = str(error).lower()
        if "response_format" in error_str and "not supported" in error_str:
            return True
        return status_code == 405 and "response_format" in error_str

    def _prompt_cache_fields(self) -> Tuple[str, ...]:
        """Request fields that take the prompt cache key. Override in subclasses.

        None where no such field is known: an endpoint may refuse a request
        with a field it does not expect.
        """
        if self.config.is_openrouter:
            # The first keeps the calls on one provider, the second is for that
            # provider's own cache.
            return ("session_id", "prompt_cache_key")
        base_url = (self.config.base_url or "").lower()
        is_openai = not self.config.azure_endpoint and (not base_url or "api.openai.com" in base_url)
        return ("prompt_cache_key",) if is_openai else ()

    def _apply_prompt_cache_key(self, create_kwargs: Dict[str, Any]) -> None:
        key, fields = current_prompt_cache_key(), self._prompt_cache_fields()
        if key and fields:
            create_kwargs["extra_body"] = {
                **(create_kwargs.get("extra_body") or {}), **dict.fromkeys(fields, key)
            }

    def _build_tool_param(self, tools: Optional[List[Dict[str, Any]]]) -> Optional[List[Dict[str, Any]]]:
        if not tools:
            return None
        # Assume tools are already in OpenAI format: {type: "function", function: {name, parameters}}
        return tools

    @property
    def _provider_tracing_name(self) -> str:
        """Provider name used for tracing and usage logging. Override in subclasses."""
        return "openai"

    def _apply_thinking_mode(self, create_kwargs: Dict[str, Any], use_thinking: bool) -> None:
        """Apply thinking mode parameters to create_kwargs. Override in subclasses.

        `reasoning_effort` (a top-level Chat Completions field: none/minimal/
        low/medium/high/xhigh/max) is the *standard* mechanism -- native to
        OpenAI o-series/gpt-5 reasoning models and Azure OpenAI o-series
        deployments, and adopted by an increasing number of OpenAI-compatible
        providers (e.g. DeepInfra, see
        https://deepinfra.com/deepseek-ai/DeepSeek-V4.1-Flash/api). It is the
        default branch below for exactly that reason: a new provider or model
        should need a bespoke branch only when it's *known* to require a
        different mechanism (or to reject this one), not to gain support for
        the standard one. Providers with such a known quirk are special-cased
        above the default and return early.
        """
        if self.config.is_alibaba:
            extra_body: Dict[str, Any] = {"enable_thinking": bool(use_thinking)}
            if use_thinking and self.config.thinking_budget is not None:
                extra_body["thinking_budget"] = self.config.thinking_budget
            create_kwargs["extra_body"] = extra_body
            return

        if (
            self.config.is_deepinfra
            and "granite-4.2" in (self.config.model or "").lower()
        ):
            # Granite 4.2 exposes thinking controls through its tokenizer chat
            # template rather than DeepInfra's usual reasoning_effort field.
            chat_template_kwargs: Dict[str, Any] = {
                "enable_thinking": bool(use_thinking)
            }
            thinking_config = self.config.thinking_config or {}
            if use_thinking and thinking_config.get("low_effort"):
                chat_template_kwargs["low_effort"] = True
            create_kwargs["extra_body"] = {
                "chat_template_kwargs": chat_template_kwargs
            }
            return

        if self.config.is_ovh and "olala" not in (self.config.model or "").lower():
            # OVH AI Endpoints (Qwen3.5 thinking models) accept neither
            # extra_body nor a reasoning_effort field; the only lever is a
            # "/no_think" soft-disable prefix.
            # Thinking-on is the model's own default and can't be tuned finer.
            # Exception: OVH's Olala models accept the standard top-level
            # `reasoning_effort` (none/low/medium/high; verified against the
            # endpoint) and ignore "/no_think", so they fall through to the
            # default branch below. extra_body is still rejected (HTTP 400).
            if self.config._thinking_explicitly_disabled():
                msgs = create_kwargs["messages"]
                if msgs and msgs[0].get("role") == "system":
                    existing = msgs[0]["content"] or ""
                    if "/no_think" not in existing:
                        msgs = [{"role": "system", "content": "/no_think " + existing}, *msgs[1:]]
                else:
                    msgs = [{"role": "system", "content": "/no_think"}] + msgs
                create_kwargs["messages"] = msgs
            return

        if self.config.is_local_compatible:
            # Self-hosted OpenAI-compatible servers (vLLM, LM Studio, ...)
            # generally don't implement reasoning_effort; known thinking-
            # capable model families toggle via the tokenizer chat template
            # instead. Terminates here either way -- never falls through to
            # reasoning_effort, which most such servers would reject outright.
            if self.config._supports_chat_template_kwargs():
                if self.config._thinking_explicitly_disabled():
                    create_kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
                elif use_thinking:
                    create_kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": True}}
            return

        thinking_config = self.config.thinking_config or {}
        level = str(thinking_config.get("level") or "").strip().lower()
        disable_levels = {"off", "none", "disabled", "disable", "0", "false"}
        if self.config._thinking_explicitly_disabled():
            create_kwargs["reasoning_effort"] = "none"
        elif level and level not in disable_levels:
            create_kwargs["reasoning_effort"] = level
        elif use_thinking:
            create_kwargs["reasoning_effort"] = "medium"

    def _build_response_format(self, structured_output: Optional[Type[BaseModel]]) -> Optional[Dict[str, Any]]:
        if structured_output is None:
            return None
        try:
            # Use OpenAI SDK helper if available to convert Pydantic to response_format
            from openai.lib._parsing._completions import type_to_response_format_param  # type: ignore

            return type_to_response_format_param(structured_output)
        except Exception:
            # Fallback: JSON schema from Pydantic
            try:
                schema = structured_output.model_json_schema()  # type: ignore[attr-defined]
            except Exception:
                schema = structured_output.schema()  # type: ignore[attr-defined]
            return {"type": "json_schema", "json_schema": {"name": structured_output.__name__, "schema": schema}}

    def _apply_prompt_based_json_format(
        self,
        create_kwargs: Dict[str, Any],
        structured_output: Optional[Type[BaseModel]],
        use_json_object: bool,
    ) -> None:
        """Fall back to a prompt-only JSON instruction instead of a native
        json_schema response_format, for providers/models that reject it
        (e.g. Alibaba, OVH, or a model that returned a 405 for json_schema).

        When ``use_json_object`` is True, still sets ``response_format`` to
        the looser ``json_object`` type (which most OpenAI-compatible APIs
        accept); otherwise omits response_format entirely.
        """
        if use_json_object:
            create_kwargs["response_format"] = {"type": "json_object"}
        else:
            create_kwargs.pop("response_format", None)

        schema_hint = ""
        if structured_output is not None:
            try:
                schema = structured_output.model_json_schema()  # type: ignore[attr-defined]
                props = schema.get("properties", {})
                required = schema.get("required", list(props.keys()))
                field_descs = ", ".join(
                    f'"{k}": {v.get("type", "string")}' for k, v in props.items()
                )
                schema_hint = (
                    f' Respond ONLY with a JSON object matching this schema: '
                    f'{{{field_descs}}}. Required fields: {required}.'
                )
            except Exception:
                schema_hint = " Respond ONLY with a valid JSON object."
        msgs = create_kwargs["messages"]
        combined_text = " ".join(
            (m.get("content") or "") for m in msgs if isinstance(m, dict)
        ).lower()
        if "json" not in combined_text or schema_hint:
            instruction = f"Respond in JSON.{schema_hint}"
            if msgs and msgs[0].get("role") == "system":
                msgs = [
                    {"role": "system", "content": msgs[0]["content"] + " " + instruction},
                    *msgs[1:],
                ]
            else:
                msgs = [{"role": "system", "content": instruction}] + msgs
            create_kwargs["messages"] = msgs

    def chat(
        self,
        *,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        structured_output: Optional[Type[BaseModel]] = None,
        system_message: Optional[str] = None,
        use_search_grounding: bool = False,
        thinking_enabled: Optional[bool] = None,
        expected_output_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        # expected_output_tokens is not used by this provider (hosted API,
        # no local-hardware timeout to size); accepted for interface parity.
        # Normalize system message by inserting/updating first system role
        if system_message:
            if messages and messages[0].get("role") == "system":
                messages = [{"role": "system", "content": system_message}] + messages[1:]
            else:
                messages = [{"role": "system", "content": system_message}] + messages
        messages = self._normalize_messages_for_tool_ids(messages)

        try:
            logger.debug(
                "openai.chat start",
                extra={
                    "llm_provider": "openai",
                    "model": self.config.model,
                    "msg_count": len(messages),
                    "has_tools": bool(tools),
                    "structured": bool(structured_output),
                    "search_grounding": use_search_grounding,
                },
            )

            create_kwargs: Dict[str, Any] = {
                "model": self.config.model,
                "messages": messages,
                "temperature": self.config.temperature,
            }
            if self.config.max_tokens is not None:
                create_kwargs["max_tokens"] = self.config.max_tokens
            if getattr(self.config, "stop_sequences", None):
                create_kwargs["stop"] = list(self.config.stop_sequences)

            # Tools (function calling)
            tool_param = self._build_tool_param(tools)
            if tool_param:
                create_kwargs["tools"] = tool_param

            # Grounding-equivalent: enable web/file search tools when requested
            # Note: Requires account access; we pass the tool spec per OpenAI docs when flag is set
            if use_search_grounding:
                grounding_tools: List[Dict[str, Any]] = []
                try:
                    grounding_tools.append({"type": "web_search"})
                except Exception:
                    pass
                try:
                    grounding_tools.append({"type": "file_search"})
                except Exception:
                    pass
                if grounding_tools:
                    # Merge with provided tools
                    if "tools" in create_kwargs and isinstance(create_kwargs["tools"], list):
                        create_kwargs["tools"] = [*create_kwargs["tools"], *grounding_tools]
                    else:
                        create_kwargs["tools"] = grounding_tools

            # Structured output via response_format
            resp_format = self._build_response_format(structured_output)
            sent_json_schema = False
            if resp_format is not None:
                # Alibaba/DashScope has two quirks with structured output:
                # 1. Requires the word "json" in the messages when response_format is set
                # 2. Does not enforce json_schema strictly — use json_object + schema instruction
                #
                # OVH AI Endpoints (Qwen3.5 thinking models) must NOT receive
                # response_format at all: the combination of thinking mode +
                # json_object exhausts max_tokens on reasoning and returns empty
                # content.  We use the same prompt-only approach as Alibaba but
                # without even setting response_format.
                if self.config.is_alibaba or self.config.is_ovh:
                    # For OVH: omit response_format entirely.
                    # For Alibaba: use simpler json_object format (doesn't enforce json_schema)
                    self._apply_prompt_based_json_format(
                        create_kwargs, structured_output, use_json_object=self.config.is_alibaba
                    )
                else:
                    create_kwargs["response_format"] = resp_format
                    sent_json_schema = True

            # Thinking mode control via extra_body.
            # - Alibaba/DashScope: {"enable_thinking": bool}
            # - vLLM / local OpenAI-compatible (e.g. Qwen3 on vLLM): when
            #   thinking is explicitly disabled in config, send
            #   {"chat_template_kwargs": {"enable_thinking": false}} so the
            #   model doesn't emit <think>…</think> blocks that produce empty
            #   content or swallow tool calls.
            # - OVH AI Endpoints: neither extra_body nor chat_template_kwargs are
            #   supported. The only way to minimise thinking tokens is to prepend
            #   "/no_think" to the system message (Qwen3 soft-disable signal).
            use_thinking = thinking_enabled if thinking_enabled is not None else self.config.thinking_enabled
            self._apply_thinking_mode(create_kwargs, use_thinking)
            # Per-call overrides must take precedence over the provider default.
            # OpenRouter accepts the standard Chat Completions reasoning_effort.
            if self.config.is_openrouter and thinking_enabled is not None:
                level = str((self.config.thinking_config or {}).get("level") or "").lower()
                create_kwargs["reasoning_effort"] = (
                    (level if level in {"minimal", "low", "medium", "high", "xhigh", "max"} else "medium")
                    if thinking_enabled else "none"
                )

            # Mistral 5 always reasons, including through OpenRouter. A caller
            # asking for no thinking gets the lowest supported effort.
            model_id = (self.config.model or "").lower().split("/")[-1]
            if self.config.is_openrouter and model_id in {
                "mistral-5-nano", "mistral-5-flash", "mistral-5-0-nano", "mistral-5-0-flash"
            }:
                level = str((self.config.thinking_config or {}).get("level") or "low").lower()
                create_kwargs["reasoning_effort"] = level if use_thinking and level in {"low", "high", "max"} else "low"

            self._apply_prompt_cache_key(create_kwargs)

            # Call API — with optional Wake-on-LAN support for local endpoints
            base_url_for_wol = self.config.base_url or self.config.azure_endpoint or ""
            default_timeout = float(self.config.timeout)
            effective_timeout = self._wake_on_lan.maybe_get_initial_timeout(
                base_url_for_wol,
                default_timeout,
            )

            # Flag used to let a non-blocking WoL re-raise escape the outer
            # try/except without being swallowed or logged as an error.
            _wol_nonblocking_reraise = False

            start = time.perf_counter()
            try:
                completion = self._client.chat.completions.create(
                    **create_kwargs,
                    timeout=effective_timeout,
                )
            except Exception as first_error:
                if self._is_connection_or_timeout_error(first_error):
                    wake_result = self._wake_on_lan.maybe_wake(base_url_for_wol, first_error)
                    if wake_result.succeeded:
                        if wake_result.warmup_seconds:
                            # Non-blocking mode: WoL packet was sent; re-raise so
                            # FallbackLLMClient can route to a secondary provider
                            # while the main server powers on.
                            logger.info(
                                "WoL sent to %s (non-blocking) — routing to secondary "
                                "for %.0fs warmup",
                                base_url_for_wol,
                                wake_result.warmup_seconds,
                            )
                            _wol_nonblocking_reraise = True
                            raise
                        retry_timeout = wake_result.retry_timeout_seconds or default_timeout
                        logger.info(
                            "Retrying OpenAI request after WoL wake with timeout=%.0fs",
                            retry_timeout,
                        )
                        completion = self._client.chat.completions.create(
                            **create_kwargs,
                            timeout=retry_timeout,
                        )
                    else:
                        raise
                elif sent_json_schema and self._is_response_format_unsupported_error(first_error):
                    # Some OpenAI-compatible models (seen on DeepInfra, e.g.
                    # ibm-granite/granite-4.2-8b) reject the native json_schema
                    # response_format with a 405/400, even though they support
                    # plain JSON output. Retry once with the same prompt-based
                    # fallback used for Alibaba/OVH instead of failing the
                    # whole attempt over to the next provider.
                    logger.warning(
                        "openai.chat: model '%s' rejected json_schema response_format "
                        "(%s); retrying with prompt-based JSON instead.",
                        self.config.model,
                        first_error,
                    )
                    self._apply_prompt_based_json_format(
                        create_kwargs, structured_output, use_json_object=True
                    )
                    sent_json_schema = False
                    completion = self._client.chat.completions.create(
                        **create_kwargs,
                        timeout=effective_timeout,
                    )
                else:
                    raise
            latency_ms = (time.perf_counter() - start) * 1000

            # Extract message
            choice = completion.choices[0] if getattr(completion, "choices", []) else None
            message = getattr(choice, "message", {}) if choice else {}
            raw_content = getattr(message, "content", None) or (message.get("content") if isinstance(message, dict) else None) or ""
            content_text = raw_content
            reasoning_text = (
                getattr(message, "reasoning", None)
                or getattr(message, "reasoning_content", None)
                or (message.get("reasoning") if isinstance(message, dict) else None)
                or (message.get("reasoning_content") if isinstance(message, dict) else None)
                or ""
            )

            # Mistral's native API returns typed text and thinking blocks.
            # Never mix thinking into the answer or use it as an answer fallback.
            if self.config.provider == "mistral" and isinstance(raw_content, list):
                def field(block, name, default=None):
                    return block.get(name, default) if isinstance(block, dict) else getattr(block, name, default)
                answer_parts, thought_parts = [], []
                for block in raw_content:
                    kind = field(block, "type")
                    if kind == "text":
                        answer_parts.append(field(block, "text", "") or "")
                    elif kind == "thinking":
                        for item in field(block, "thinking", []) or []:
                            if field(item, "type") == "text":
                                thought_parts.append(field(item, "text", "") or "")
                content_text = "".join(answer_parts)
                reasoning_text = "".join(thought_parts) or reasoning_text

            # Strip <think>...</think> blocks that some models (e.g. Qwen3 on
            # vLLM with thinking mode ON) embed in content.  This is the
            # fallback for cases where chat_template_kwargs didn't reach the
            # model or the model ignores it.  Extraction must happen before tool
            # call parsing so tags don't interfere with <tool_call> detection.
            if content_text and "<think>" in content_text:
                import re as _re
                content_text = _re.sub(r"<think>.*?</think>", "", content_text, flags=_re.DOTALL).strip()

            raw_tool_calls = getattr(message, "tool_calls", None) or (message.get("tool_calls") if isinstance(message, dict) else None) or []
            tool_calls = normalize_tool_calls(raw_tool_calls)

            # Fallback: some models (e.g. Qwen on vLLM) emit tool calls as
            # XML-like tags inside the content text instead of populating the
            # structured tool_calls field.  Parse them out when tools were
            # requested but no structured calls were returned.
            if not tool_calls and tools and "<tool_call>" in content_text:
                text_tool_calls, content_text = parse_text_tool_calls(content_text)
                if text_tool_calls:
                    tool_calls = text_tool_calls
                    logger.debug(
                        "Parsed %d text-based tool call(s) from content",
                        len(tool_calls),
                    )

            # Some vLLM setups emit tool calls (or even full answers) in the
            # `reasoning` field while leaving `content` empty. Recover tool
            # calls from reasoning when possible.
            if not tool_calls and tools and reasoning_text and "<tool_call>" in reasoning_text:
                text_tool_calls, reasoning_text = parse_text_tool_calls(reasoning_text)
                if text_tool_calls:
                    tool_calls = text_tool_calls
                    logger.debug(
                        "Parsed %d text-based tool call(s) from reasoning",
                        len(tool_calls),
                    )

            # If thinking is disabled but provider still placed the final answer
            # in `reasoning`, use it as a fallback content channel so callers
            # do not receive an empty assistant response.
            if not content_text and not tool_calls and reasoning_text and not bool(use_thinking) and not isinstance(raw_content, list):
                content_text = reasoning_text.strip()
            usage = getattr(completion, "usage", {}) or {}
            # Every provider returns usage as a plain dict; the SDK's
            # CompletionUsage object broke callers reading usage.get(...).
            if not isinstance(usage, dict) and hasattr(usage, "model_dump"):
                usage = usage.model_dump(exclude_none=True)
            cache_counts = cache_token_counts(usage)
            if isinstance(usage, dict):
                usage.update(cache_counts)

            # Log service usage to OpenTelemetry/OpenSearch (replaces Langfuse tracing)
            try:
                input_tokens = getattr(usage, "prompt_tokens", None) or (usage.get("prompt_tokens") if isinstance(usage, dict) else None)
                output_tokens = getattr(usage, "completion_tokens", None) or (usage.get("completion_tokens") if isinstance(usage, dict) else None)
                total_tokens = getattr(usage, "total_tokens", None) or (usage.get("total_tokens") if isinstance(usage, dict) else None)

                if total_tokens is None and input_tokens is not None and output_tokens is not None:
                    total_tokens = input_tokens + output_tokens

                tokens_per_second = None
                if total_tokens is not None and latency_ms > 0:
                    tokens_per_second = (total_tokens / latency_ms) * 1000

                if isinstance(usage, dict):
                    usage["latency_ms"] = latency_ms
                    if tokens_per_second is not None:
                        usage["tokens_per_second"] = tokens_per_second

                trace_metadata = {
                    "gen_ai.system": self._provider_tracing_name,
                    "gen_ai.request.model": self.config.model,
                    "gen_ai.usage.input_tokens": input_tokens,
                    "gen_ai.usage.output_tokens": output_tokens,
                    "gen_ai.usage.cache_read.input_tokens": cache_counts.get("cached_tokens"),
                    "gen_ai.usage.cache_creation.input_tokens": cache_counts.get("cache_write_tokens"),
                    "tokens.total": total_tokens,
                    "gen_ai.response.latency_ms": latency_ms,
                    "latency_ms": latency_ms,
                    "tokens_per_second": tokens_per_second,
                    "features.structured_output": str(bool(structured_output)).lower(),
                    "features.tools": str(bool(tools)).lower(),
                    "features.search_grounding": str(use_search_grounding).lower(),
                }
                add_trace_metadata({k: v for k, v in trace_metadata.items() if v is not None})
                
                if structured_output is None:
                    response_format_value = "text"
                elif self.config.is_alibaba or self.config.is_ovh or not sent_json_schema:
                    # These send a prompt-only JSON instruction rather than a
                    # native schema-bound response_format (see above). The
                    # `not sent_json_schema` case covers a model that rejected
                    # json_schema and was retried with the prompt-based fallback.
                    response_format_value = "json"
                else:
                    response_format_value = "structured"
                # Report what was actually put on the wire, not just what was
                # configured -- reasoning_effort (DeepInfra) is a top-level
                # kwarg; the Alibaba/Granite low_effort flag lives in extra_body.
                thinking_level_sent = create_kwargs.get("reasoning_effort")
                if thinking_level_sent is None:
                    extra_body_for_log = create_kwargs.get("extra_body") or {}
                    if isinstance(extra_body_for_log, dict):
                        chat_template_kwargs_for_log = extra_body_for_log.get("chat_template_kwargs") or {}
                        if use_thinking and chat_template_kwargs_for_log.get("low_effort"):
                            thinking_level_sent = "low"
                call_id = log_llm_usage(
                    provider=self._provider_tracing_name,
                    model=self.config.model,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    total_tokens=total_tokens,
                    latency_ms=latency_ms,
                    structured=bool(structured_output),
                    has_tools=bool(tools),
                    search_grounding=use_search_grounding,
                    thinking_enabled=bool(use_thinking),
                    thinking_level=thinking_level_sent,
                    response_format=response_format_value,
                    host=self.config.azure_endpoint or self.config.base_url or "https://api.openai.com",
                    **cache_counts,
                )
                capture_llm_payload(
                    call_id=call_id,
                    provider=self._provider_tracing_name,
                    model=self.config.model,
                    messages=messages,
                    response_text=content_text,
                    force_enabled=self.config.payload_capture,
                )
            except Exception as e:
                # Service usage logging should never break the call
                logger.warning(f"Failed to log LLM usage: {e}")

            # If structured_output requested, attempt to validate
            if resp_format is not None and structured_output is not None:
                import json as _json
                from ..json_parser import parse_structured_output as _parse_structured_output

                # Attempt 1: native SDK validation
                parsed_dict: Any = None
                try:
                    validated = structured_output.model_validate_json(content_text)  # type: ignore[attr-defined]
                    parsed_dict = validated.model_dump()
                except Exception:
                    pass

                # Attempt 2: comprehensive fuzzy recovery (handles markdown fences,
                # schema-echo, schema-as-instance, key normalisation, nested dicts,
                # Literal/enum coercion).
                if parsed_dict is None:
                    parsed_dict = _parse_structured_output(content_text, structured_output) if content_text else None

                # Attempt 3: a stop sequence ended the output between JSON
                # tokens (it cannot match inside a JSON string), so the object
                # is complete up to its closing brackets.
                if parsed_dict is None and content_text and getattr(self.config, "stop_sequences", None):
                    from ..json_parser import close_truncated_json as _close_truncated_json

                    closed = _close_truncated_json(content_text)
                    if closed is not None:
                        parsed_dict = _parse_structured_output(closed, structured_output)
                        if parsed_dict is not None:
                            logger.info(
                                "openai: output ended by a stop sequence; closed the JSON "
                                "object (%d chars) and validated it against %s",
                                len(content_text),
                                structured_output.__name__,
                            )

                if parsed_dict is not None:
                    return {
                        "content": parsed_dict,
                        "structured": True,
                        "tool_calls": tool_calls or [],
                        "usage": usage,
                        "thinking": reasoning_text,
                        "text": content_text,
                        "content_json": _json.dumps(parsed_dict, ensure_ascii=False, default=str),
                    }

                # All recovery failed – return unstructured so callers can decide.
                logger.warning(
                    "openai: structured output could not be validated against %s; "
                    "falling back to unstructured text",
                    structured_output.__name__,
                )
                return {
                    "content": content_text,
                    "structured": False,
                    "tool_calls": tool_calls or [],
                    "usage": usage,
                    "thinking": reasoning_text,
                    "text": content_text,
                }

            # Plain text
            return {
                "content": content_text,
                "structured": False,
                "tool_calls": tool_calls or [],
                "usage": usage,
                "thinking": reasoning_text,
            }
        except Exception as e:
            import openai as _openai
            # Non-blocking WoL re-raise: propagate cleanly so FallbackLLMClient
            # can route to a secondary provider. Do not log — already logged above.
            if _wol_nonblocking_reraise:
                raise
            # For classifiable transient errors (rate limit, timeout, connection),
            # re-raise directly so FallbackLLMClient can classify the real exception
            # type, mark the provider unhealthy with the right TTL, and log exactly
            # once. Swallowing these into error dicts causes double-logging.
            classifiable_types = tuple(
                error_type
                for error_type in (
                    getattr(_openai, "RateLimitError", None),
                    getattr(_openai, "APITimeoutError", None),
                    getattr(_openai, "APIConnectionError", None),
                )
                if isinstance(error_type, type)
            )
            if classifiable_types and isinstance(e, classifiable_types):
                raise
            # 400 bad requests are often expected provider/config mismatches
            # (for example vLLM tool calling not enabled yet). Do not emit a
            # traceback here; let the fallback layer classify and log once.
            bad_request_type = getattr(_openai, "BadRequestError", None)
            if isinstance(bad_request_type, type) and isinstance(e, bad_request_type):
                raise
            # 404 is a configuration problem (wrong model name or base_url). Log a
            # helpful diagnostic before re-raising so it is visible in the provider
            # log without relying on the caller to decode the raw API error.
            not_found_type = getattr(_openai, "NotFoundError", None)
            if isinstance(not_found_type, type) and isinstance(e, not_found_type):
                endpoint = self.config.azure_endpoint or self.config.base_url or "https://api.openai.com"
                logger.error(
                    "openai.chat: model '%s' not found at '%s'. "
                    "Check that the model name and base_url are correct.",
                    self.config.model,
                    endpoint,
                )
                raise
            # response_format rejected by the model even after the prompt-based
            # retry (or a non-405 variant of the same error) — this is a known,
            # permanent model/provider limitation, not a bug. Log without a
            # traceback and re-raise for the fallback layer to classify.
            if self._is_response_format_unsupported_error(e):
                logger.warning(
                    "openai.chat: model '%s' does not support structured JSON "
                    "output (response_format rejected): %s",
                    self.config.model,
                    e,
                )
                raise
            # Any other recognized failure category (rate limit, server error,
            # auth, further config mismatches, etc. — anything classify_error
            # can name) is an expected operational failure, not a bug in this
            # provider. Log a concise warning instead of a traceback; still
            # returned as an error dict below so FallbackLLMClient's single
            # classification/logging pass (not a second one here) drives retry
            # and health-tracking. Only a genuinely unclassified error gets a
            # full traceback, since that is the case worth investigating here.
            error_reason = classify_error(e)
            if error_reason != "unknown":
                logger.warning(
                    "openai.chat: model '%s' request failed (classified as: %s): %s",
                    self.config.model,
                    error_reason,
                    e,
                )
            else:
                logger.exception("openai.chat failed")
            return {
                "error": str(e),
                "content": None,
                "structured": structured_output is not None,
                "tool_calls": [],
                "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
                "latency_ms": 0,
            }
