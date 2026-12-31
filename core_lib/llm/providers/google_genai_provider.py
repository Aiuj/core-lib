"""Google GenAI provider using the official google.genai SDK.

Docs consulted via Context7 show structured outputs with Pydantic are supported
by passing response_mime_type='application/json' and response_schema=MyModel to
GenerateContentConfig, and chat via client.chats.create(...).send_message(...).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Type
import os
import time
import json
from contextlib import contextmanager
try:
    from google import genai
except ImportError:
    genai = None  # type: ignore[assignment]


from pydantic import BaseModel

from .base import BaseProvider, normalize_tool_calls
from ..llm_config import LLMConfig
from dataclasses import dataclass
from typing import Optional, Dict, Any
from core_lib import get_module_logger
from core_lib.llm.cache_usage import cache_token_counts
from core_lib.tracing.tracing import add_trace_metadata
from core_lib.tracing.service_usage import log_llm_usage
from core_lib.tracing.payload_capture import capture_llm_payload
from core_lib.llm.rate_limiter import RateLimitConfig, RateLimiter
from core_lib.llm.retry import RetryConfig, retry_handler
from core_lib.llm.json_parser import (
    parse_structured_output,
    augment_prompt_for_json,
    extract_json_from_text,
    _is_pydantic_schema_echo,
)
from core_lib.llm.provider_health import classify_error

logger = get_module_logger()

# Global flag to ensure instrumentation happens only once
_instrumentation_initialized = False


@contextmanager
def _prefer_gemini_api_key_env(api_key: Optional[str] = None):
    """Temporarily prefer GEMINI_API_KEY over GOOGLE_API_KEY for google.genai SDK.

    The google.genai SDK currently prefers GOOGLE_API_KEY when both variables are
    set, even when an explicit `api_key=` is passed to Client(...). To avoid
    ambiguous runtime behavior and spurious warnings, we temporarily remove
    GOOGLE_API_KEY and set GEMINI_API_KEY to the selected provider key while
    constructing the client.
    """
    key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_GENAI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        yield
        return

    had_google = "GOOGLE_API_KEY" in os.environ
    had_gemini = "GEMINI_API_KEY" in os.environ
    prev_google = os.environ.get("GOOGLE_API_KEY")
    prev_gemini = os.environ.get("GEMINI_API_KEY")

    try:
        if had_google and had_gemini and prev_google != prev_gemini:
            logger.debug(
                "Both GOOGLE_API_KEY and GEMINI_API_KEY are set with different values. "
                "Temporarily preferring configured Gemini key for client initialization."
            )
        os.environ.pop("GOOGLE_API_KEY", None)
        os.environ["GEMINI_API_KEY"] = key
        yield
    finally:
        if had_google:
            os.environ["GOOGLE_API_KEY"] = prev_google or ""
        else:
            os.environ.pop("GOOGLE_API_KEY", None)

        if had_gemini:
            os.environ["GEMINI_API_KEY"] = prev_gemini or ""
        else:
            os.environ.pop("GEMINI_API_KEY", None)


def _get_http_timeout_ms() -> int:
    """Get Google GenAI HTTP timeout in milliseconds.

    Uses GOOGLE_GENAI_HTTP_TIMEOUT_MS when set; defaults to 60000ms.
    """
    raw = os.getenv("GOOGLE_GENAI_HTTP_TIMEOUT_MS", "").strip()
    if not raw:
        return 60_000
    try:
        timeout = int(raw)
        if timeout > 0:
            return timeout
    except ValueError:
        pass
    logger.warning("Invalid GOOGLE_GENAI_HTTP_TIMEOUT_MS=%r, falling back to 60000", raw)
    return 60_000


_GEMINI_UNSUPPORTED_SCHEMA_KEYS = {
    "additionalProperties",
    "pattern",
    "minLength",
    "maxLength",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "minItems",
    "maxItems",
    "uniqueItems",
}


def _clean_schema_for_gemini(schema: Dict[str, Any]) -> Dict[str, Any]:
    """Remove additionalProperties and complex constraints from JSON schema recursively.
    
    The Gemini API does not support 'additionalProperties' and has strict state limits
    on its finite-state grammar compiler. Complex value matchers (regex patterns,
    string length bounds, min/max numbers, and array item limits) cause 400 INVALID_ARGUMENT
    ('The specified schema produces a constraint that has too many states for serving').
    
    This function recursively strips those keys while preserving type, properties,
    required, items, enum, and description for reliable structured decoding.
    
    Additionally, Gemini 2.0 requires an explicit 'propertyOrdering' list to define
    the preferred structure. We derive this from the keys of the 'properties' dict.
    
    Args:
        schema: JSON schema dictionary (from Pydantic's model_json_schema())
        
    Returns:
        Cleaned schema without unsupported constraints and with propertyOrdering
    """
    if not isinstance(schema, dict):
        return schema
    
    cleaned = {}
    for key, value in schema.items():
        # Skip unsupported / state-heavy schema fields entirely
        if key in _GEMINI_UNSUPPORTED_SCHEMA_KEYS:
            continue
        # Recursively clean nested dicts
        if isinstance(value, dict):
            cleaned[key] = _clean_schema_for_gemini(value)
        # Recursively clean lists of dicts
        elif isinstance(value, list):
            cleaned[key] = [
                _clean_schema_for_gemini(item) if isinstance(item, dict) else item
                for item in value
            ]
        else:
            cleaned[key] = value
            
    # Add propertyOrdering if this is an object with properties
    if "properties" in cleaned and isinstance(cleaned["properties"], dict):
        cleaned["propertyOrdering"] = list(cleaned["properties"].keys())
        
    return cleaned



@dataclass
class GeminiConfig(LLMConfig):
    api_key: Optional[str]
    base_url: str = "https://generativelanguage.googleapis.com"
    safety_settings: Optional[Dict[str, Any]] = None
    project: Optional[str] = None
    location: Optional[str] = None
    service_account_file: Optional[str] = None
    thinking_config: Optional[Dict[str, Any]] = None
    http_timeout_ms: Optional[int] = None

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gemini-1.5-flash",
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        thinking_enabled: bool = False,
        thinking_config: Optional[Dict[str, Any]] = None,
        base_url: str = "https://generativelanguage.googleapis.com",
        safety_settings: Optional[Dict[str, Any]] = None,
        project: Optional[str] = None,
        location: Optional[str] = None,
        service_account_file: Optional[str] = None,
        http_timeout_ms: Optional[int] = None,
        payload_capture: Optional[bool] = None,
    ):
        super().__init__("gemini", model, temperature, max_tokens, thinking_enabled, payload_capture)
        self.api_key = api_key
        self.base_url = base_url
        self.safety_settings = safety_settings or {
            "HARM_CATEGORY_HARASSMENT": "BLOCK_ONLY_HIGH",
            "HARM_CATEGORY_HATE_SPEECH": "BLOCK_ONLY_HIGH",
            "HARM_CATEGORY_SEXUALLY_EXPLICIT": "BLOCK_ONLY_HIGH",
            "HARM_CATEGORY_DANGEROUS_CONTENT": "BLOCK_ONLY_HIGH",
        }
        self.project = project
        self.location = location
        self.service_account_file = service_account_file
        self.thinking_config = dict(thinking_config) if thinking_config else None
        self.http_timeout_ms = http_timeout_ms

    @classmethod
    def from_env(cls) -> "GeminiConfig":
        import os

        def get_env(*names, default=None):
            for name in names:
                val = os.getenv(name)
                if val is not None:
                    return val
            return default

        api_key = get_env("GEMINI_API_KEY", "GOOGLE_GENAI_API_KEY", "GOOGLE_API_KEY", default=None)
        model = get_env("GEMINI_MODEL", "GOOGLE_GENAI_MODEL", "GOOGLE_GENAI_MODEL_DEFAULT", default="gemini-1.5-flash")
        temperature = float(get_env("GEMINI_TEMPERATURE", "GOOGLE_GENAI_TEMPERATURE", default="0.1"))
        max_tokens_env = get_env("GEMINI_MAX_TOKENS", "GOOGLE_GENAI_MAX_TOKENS")
        max_tokens = int(max_tokens_env) if max_tokens_env is not None else None
        thinking_enabled = get_env("GEMINI_THINKING_ENABLED", "GOOGLE_GENAI_THINKING_ENABLED", default="false").lower() == "true"
        thinking_level = get_env("GEMINI_THINKING_LEVEL", "GOOGLE_GENAI_THINKING_LEVEL", default=None)
        thinking_budget_env = get_env("GEMINI_THINKING_BUDGET", "GOOGLE_GENAI_THINKING_BUDGET", default=None)
        include_thoughts_env = get_env("GEMINI_INCLUDE_THOUGHTS", "GOOGLE_GENAI_INCLUDE_THOUGHTS", default=None)
        base_url = get_env("GEMINI_BASE_URL", "GOOGLE_GENAI_BASE_URL", default="https://generativelanguage.googleapis.com")
        
        project = get_env("GOOGLE_CLOUD_PROJECT", "GOOGLE_PROJECT_ID")
        location = get_env("GOOGLE_CLOUD_LOCATION", "GOOGLE_CLOUD_REGION")
        service_account_file = get_env("GOOGLE_APPLICATION_CREDENTIALS", "GEMINI_SERVICE_ACCOUNT_FILE")

        thinking_config: Optional[Dict[str, Any]] = None
        if thinking_level is not None or thinking_budget_env is not None or include_thoughts_env is not None:
            thinking_config = {}
            if thinking_level is not None:
                thinking_config["level"] = str(thinking_level).lower()
            if thinking_budget_env is not None:
                thinking_config["budget"] = int(thinking_budget_env)
            if include_thoughts_env is not None:
                thinking_config["include_thoughts"] = str(include_thoughts_env).lower() == "true"

        return cls(
            api_key=api_key,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            thinking_enabled=thinking_enabled,
            thinking_config=thinking_config,
            base_url=base_url,
            project=project,
            location=location,
            service_account_file=service_account_file,
        )

class GoogleGenAIProvider(BaseProvider):
    """Provider implementation for Google GenAI (Gemini).

    Includes a lightweight in-process rate limiter enforcing per-model
    requests-per-minute (RPM) ceilings derived from a hardcoded table. Token
    and daily limits are currently not enforced client-side. The limiter is
    best-effort and fail-soft: if acquisition raises, the request proceeds.
    
    Also includes retry logic with exponential backoff for transient failures
    such as rate limits, server errors, and network issues.
    """

    # Hardcoded per-model request-per-minute limits. Keys are lowercase substrings
    # we expect to find in the configured model name for a match. These values
    # reflect only RPM (requests per minute); TPM/RPD intentionally ignored for now.
    _MODEL_RPM: Dict[str, int] = {
        "gemini-3.6-flash": 30,       # Gemini 3.6 Flash
        "gemini-3.5-flash-lite": 120, # Gemini 3.5 Flash-Lite
        "gemini-3.5-flash": 30,       # Gemini 3.5 Flash
        "gemini-3.1-pro": 10,         # Gemini 3.1 Pro
        "gemini-3.1-flash-lite": 120, # Gemini 3.1 Flash-Lite
        "gemini-3-pro-preview": 5,    # Gemini 3.0 Pro
        "gemini-3-flash-preview": 30, # Gemini 3.0 Flash
        "gemini-2.5-pro": 10,         # Gemini 2.5 Pro
        "gemini-2.5-flash-lite": 120, # Gemini 2.5 Flash-Lite
        "gemini-2.5-flash": 30,       # Gemini 2.5 Flash
        "gemma-4": 60,                # Gemma 4
        "embedding": 600,             # Gemini Embedding models
    }
    
    # Models known to NOT support native JSON mode (structured output)
    # These will automatically use fallback JSON parsing
    _NO_JSON_MODE_MODELS: List[str] = [
        "gemma",  # All Gemma models (gemma-2, gemma-3, etc.)
    ]

    def __init__(self, config: GeminiConfig) -> None:  # type: ignore[override]
        super().__init__(config)

        # Lazy import to avoid hard dependency if unused
        import os
        from google import genai  # type: ignore

        # Resolve project and location: config > env var > None
        project = config.project or os.getenv("GOOGLE_CLOUD_PROJECT") or os.getenv("GOOGLE_PROJECT_ID")
        location = config.location or os.getenv("GOOGLE_CLOUD_LOCATION") or os.getenv("GOOGLE_CLOUD_REGION")

        # Determine mode: Vertex AI when service account + project + location are set; otherwise AI Studio.
        use_vertex = bool(project and location and config.service_account_file)

        if use_vertex:
            # Vertex AI Mode
            client_kwargs = {
                "vertexai": True,
                "project": project,
                "location": location,
            }
            
            # Application Credentials from file (if provided)
            # This allows overriding the default ADC or env var credentials for specific providers
            if config.service_account_file:
                try:
                    from google.oauth2 import service_account
                    # Explicitly set cloud-platform scope ensuring access to Vertex AI
                    scopes = ['https://www.googleapis.com/auth/cloud-platform']
                    credentials = service_account.Credentials.from_service_account_file(
                        config.service_account_file, 
                        scopes=scopes
                    )
                    client_kwargs["credentials"] = credentials
                    # Note: When using credentials object, we don't need to pass api_key is ignored in vertex mode usually
                except ImportError:
                    logger.warning("google-auth not installed, cannot load service_account_file. Install with 'pip install google-auth'")
                except Exception as e:
                    logger.error(f"Failed to load service account file: {e}")
            
            http_timeout_ms = config.http_timeout_ms if config.http_timeout_ms is not None else _get_http_timeout_ms()
            self._client = genai.Client(
                **client_kwargs,
                http_options={"timeout": http_timeout_ms, "retry_options": None},  # ms; no SDK-internal retries
            )
        else:
            # AI Studio (Standard) Mode
            http_timeout_ms = config.http_timeout_ms if config.http_timeout_ms is not None else _get_http_timeout_ms()
            with _prefer_gemini_api_key_env(config.api_key):
                self._client = genai.Client(
                    api_key=config.api_key,
                    http_options={"timeout": http_timeout_ms, "retry_options": None},  # ms; no SDK-internal retries
                )

        logger.debug(f"Configured Google GenAI HTTP timeout: {http_timeout_ms}ms")

        # Instrument only once globally to avoid "already instrumented" warnings
        global _instrumentation_initialized
        if not _instrumentation_initialized:
            from openinference.instrumentation.google_genai import GoogleGenAIInstrumentor
            GoogleGenAIInstrumentor().instrument()
            _instrumentation_initialized = True
            logger.debug("Initialized Google GenAI instrumentation")

        # Initialize a rate limiter based on model RPM. We derive a conservative
        # per-second rate as max(1, RPM/60). If model not found, default to 60 RPM.
        # Vertex AI has much higher rate limits than AI Studio, so we apply a
        # multiplier when running in Vertex mode.
        self._is_vertex = use_vertex
        self._location = location  # Cloud region for Vertex AI (e.g. "us-central1")
        model_lc = (config.model or "").lower()
        rpm = 60  # default fallback
        # Choose the most specific matching key (longest substring match)
        matches = [k for k in self._MODEL_RPM.keys() if k in model_lc]
        if matches:
            matches.sort(key=len, reverse=True)
            rpm = self._MODEL_RPM[matches[0]]
        # Vertex AI typically allows 10-200x higher RPM than AI Studio free tier
        if use_vertex:
            rpm = max(rpm * 30, 300)
        rps = max(1.0 / 60.0, rpm / 60.0)  # ensure non-zero; may be fractional
        self._rate_limiter = RateLimiter(
            RateLimitConfig(requests_per_minute=rpm, requests_per_second=rps)
        )
        logger.debug(
            "Initialized Gemini rate limiter",
            extra={"model": config.model, "rpm": rpm, "rps": rps, "vertex": use_vertex},
        )

        # Configure retry logic for common transient failures
        # Identify retryable exceptions from google-genai and google.api_core
        retryable_exceptions = []
        try:
            import google.api_core.exceptions as gac_exceptions  # type: ignore[import-not-found,import-untyped]
            retryable_exceptions.extend([
                getattr(gac_exceptions, "ResourceExhausted", Exception),     # 429 rate limits
                getattr(gac_exceptions, "ServiceUnavailable", Exception),    # 503 service unavailable
                getattr(gac_exceptions, "InternalServerError", Exception),   # 500 internal errors
                getattr(gac_exceptions, "DeadlineExceeded", Exception),      # 504 gateway timeout
                getattr(gac_exceptions, "TooManyRequests", Exception),       # Additional rate limit variant
            ])
        except ImportError:
            # google.api_core might not be available in all setups
            pass

        # Add google.genai specific errors — but NOT ServerError (503/504 overload).
        # 503 UNAVAILABLE and 504 DEADLINE_EXCEEDED mean the provider is overwhelmed;
        # retrying within the same provider wastes time — let the fallback client move on.
        # Only ClientError variants that are genuinely transient (e.g. brief 500 internal)
        # are excluded here so they fall through immediately to the fallback chain.
        try:
            from google.genai import errors as genai_errors
            # Intentionally NOT including genai_errors.ServerError here.
            # 503/504 from Gemini mean the model is overloaded — no point retrying.
            _ = genai_errors  # imported for reference; no exceptions added
        except ImportError:
            pass

        # Add common network-level exceptions (brief transient glitches worth one retry)
        retryable_exceptions.extend([
            ConnectionError,
            TimeoutError,
        ])

        self._retry_config = RetryConfig(
            max_retries=3,
            base_delay=1.0,
            max_delay=30.0,
            retry_on_exceptions=tuple(retryable_exceptions) if retryable_exceptions else (Exception,),
        )
        logger.debug(
            "Initialized Gemini retry config",
            extra={"max_retries": self._retry_config.max_retries, "retryable_exceptions_count": len(retryable_exceptions)},
        )

    def _supports_json_mode(self) -> bool:
        """Check if the current model supports native JSON mode.
        
        Returns:
            True if model supports native structured output, False otherwise
        """
        model_lc = (self.config.model or "").lower()
        for no_json_model in self._NO_JSON_MODE_MODELS:
            if no_json_model in model_lc:
                return False
        return True
    
    def close(self) -> None:
        """Close the underlying google-genai client."""
        client = getattr(self, "_client", None)
        if client is None:
            return
        try:
            close_method = getattr(client, "close", None)
            if callable(close_method):
                close_method()
        except Exception as exc:
            logger.debug("Gemini client close failed", extra={"error": str(exc)})

    def _extract_text_from_response(self, resp: Any) -> str:
        """Extract text from response, handling non-text parts without warnings.
        
        When thinking mode is enabled, responses include thought_signature parts.
        Accessing resp.text triggers a warning. Instead, we manually extract text
        from all candidates and parts.
        
        Args:
            resp: Response from generate_content or send_message
            
        Returns:
            Extracted text content, concatenated from all text parts
        """
        try:
            # Try to access candidates directly to avoid .text warning
            candidates = getattr(resp, "candidates", [])
            if candidates and len(candidates) > 0:
                content = getattr(candidates[0], "content", None)
                if content:
                    parts = getattr(content, "parts", [])
                    text_parts = []
                    for part in parts:
                        # Extract text from text parts only
                        part_text = getattr(part, "text", None)
                        if part_text and getattr(part, "thought", None) is not True:
                            text_parts.append(part_text)
                    if text_parts:
                        return "".join(text_parts)
                    if not parts:
                        return getattr(resp, "text", "")
                    return ""
            # Fallback to .text attribute if candidates approach fails
            # This may trigger the warning but ensures we always get content
            return getattr(resp, "text", "")
        except Exception:
            # Ultimate fallback
            return getattr(resp, "text", "")

    def _to_genai_messages(self, messages: List[Dict[str, Any]]) -> Any:
        """Convert OpenAI-style messages to google.genai content.

        For text-only messages, returns a flat string prompt (simple path).
        For multimodal messages (containing image parts), returns a list of
        google.genai Part objects that the model can process natively.
        """
        has_multimodal = any(
            isinstance(m.get("content"), list) for m in messages
        )

        if not has_multimodal:
            # Fast path: text-only → flat string
            parts: List[str] = []
            for m in messages:
                role = m.get("role", "user")
                content = m.get("content", "")
                if role == "system":
                    parts.append(f"System: {content}")
                elif role in ("assistant", "ai"):
                    parts.append(f"Assistant: {content}")
                else:
                    parts.append(f"User: {content}")
            return "\n".join(parts)

        # Multimodal path: convert to google.genai Part objects
        import base64
        from google.genai import types  # type: ignore

        genai_parts = []
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")

            if isinstance(content, str):
                if role == "system":
                    genai_parts.append(types.Part.from_text(text=f"System: {content}"))
                elif role in ("assistant", "ai"):
                    genai_parts.append(types.Part.from_text(text=f"Assistant: {content}"))
                else:
                    genai_parts.append(types.Part.from_text(text=content))
            elif isinstance(content, list):
                # OpenAI-style content parts
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    part_type = part.get("type", "")
                    if part_type == "text":
                        genai_parts.append(types.Part.from_text(text=part.get("text", "")))
                    elif part_type == "image_url":
                        image_url_obj = part.get("image_url", {})
                        url = image_url_obj.get("url", "")
                        if url.startswith("data:"):
                            # data:image/png;base64,<data>
                            header, b64_data = url.split(",", 1)
                            mime = header.split(":")[1].split(";")[0]
                            image_bytes = base64.b64decode(b64_data)
                            genai_parts.append(types.Part.from_bytes(
                                data=image_bytes,
                                mime_type=mime,
                            ))
                        else:
                            # External URL — use from_uri
                            genai_parts.append(types.Part.from_uri(
                                file_uri=url,
                                mime_type="image/png",
                            ))

        return genai_parts

    def _build_config(
        self,
        *,
        structured_output: Optional[Type[BaseModel]],
        tools: Optional[List[Dict[str, Any]]] = None,
        system_message: Optional[str] = None,
        use_search_grounding: bool = False,
        thinking_enabled_override: Optional[bool] = None,
        cached_content: Optional[str] = None,
        thinking_meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Build the google-genai `generate_content`/`send_message` kwargs.

        When `thinking_meta` is passed (an empty dict), it is filled in with
        the resolved `enabled`/`level` decision for observability -- see the
        `log_llm_usage(thinking_enabled=..., thinking_level=...)` call in
        `chat()`, which can't otherwise see what this method decided (the
        SDK's `types.ThinkingConfig` only carries a token budget, not the
        semantic level that produced it).
        """
        from google.genai import types  # type: ignore

        cfg: Dict[str, Any] = {
            "temperature": self.config.temperature,
        }
        
        # Explicit Context Caching support
        if cached_content:
            if system_message:
                logger.warning(
                    "System message provided with cached_content; this may be ignored or cause errors "
                    "as system instructions should be baked into the cache."
                )

        if getattr(self.config, "max_tokens", None) is not None:
            cfg["max_output_tokens"] = self.config.max_tokens

        # Thinking configuration (Gemini 2.5/3.x)
        try:
            model_lc = (self.config.model or "").lower()
            supports_thinking = ("gemini-2.5" in model_lc) or ("gemini-3" in model_lc)

            level_budget_map = {
                "low": 1024,
                "medium": 4096,
                "high": 8192,
                "max": 16384,
                "intense": 16384,
            }
            disable_levels = {"off", "none", "disabled", "disable", "0"}

            # precedence: chat override > config
            enabled = thinking_enabled_override
            if enabled is None:
                enabled = getattr(self.config, "thinking_enabled", False)

            cfg_thinking = getattr(self.config, "thinking_config", None) or {}
            if not isinstance(cfg_thinking, dict):
                cfg_thinking = {}

            if "enabled" in cfg_thinking and thinking_enabled_override is None:
                enabled = bool(cfg_thinking.get("enabled"))

            raw_level = cfg_thinking.get("level")
            level = str(raw_level).lower().strip() if raw_level is not None else None

            raw_budget = cfg_thinking.get("budget")
            budget: Optional[int] = None
            if raw_budget is not None:
                try:
                    budget = max(0, int(raw_budget))
                except Exception:
                    budget = None

            include_thoughts_raw = cfg_thinking.get("include_thoughts")
            include_thoughts = bool(include_thoughts_raw) if include_thoughts_raw is not None else None

            if supports_thinking:
                # IMPORTANT:
                # Do NOT implicitly disable thinking just because the effective
                # boolean default is False. Some models (e.g. gemini-3.1-pro-preview)
                # require thinking mode and reject thinking_budget=0.
                #
                # We only send an explicit disable (thinking_budget=0) when the
                # caller/config *explicitly* requests it via:
                # - thinking_enabled_override=False
                # - thinking_config.enabled=False
                # - thinking_config.level in disable levels
                # - thinking_config.budget == 0
                explicit_disable = False
                if thinking_enabled_override is False:
                    explicit_disable = True
                elif thinking_enabled_override is None and cfg_thinking.get("enabled") is False:
                    explicit_disable = True

                disable_requested = explicit_disable
                if level in disable_levels:
                    disable_requested = True
                if budget == 0:
                    disable_requested = True

                # These Gemini 3 models use discrete levels; even their lowest
                # level may think. A numeric budget is deprecated for Gemini 3.
                level_models = ("gemini-3.1-flash-lite", "gemini-3.5-flash-lite", "gemini-3.8-flash")
                if (any(model_lc.startswith(name) for name in level_models)
                        and (disable_requested or enabled is True or level)
                        and (budget is None or budget == 0)):
                    lowest = "low" if model_lc.startswith("gemini-3.8-flash") else "minimal"
                    selected_level = lowest if disable_requested else (level or "medium")
                    if selected_level not in {"minimal", "low", "medium", "high"} or (lowest == "low" and selected_level == "minimal"):
                        raise ValueError(f"Unsupported thinking level {selected_level!r} for {self.config.model}")
                    thinking_kwargs = {"thinking_level": selected_level}
                    if include_thoughts is not None:
                        thinking_kwargs["include_thoughts"] = include_thoughts
                    elif enabled is True and not disable_requested:
                        thinking_kwargs["include_thoughts"] = True
                    cfg["thinking_config"] = types.ThinkingConfig(**thinking_kwargs)
                    if thinking_meta is not None:
                        thinking_meta["enabled"] = True
                        thinking_meta["level"] = selected_level
                elif disable_requested:
                    cfg["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
                    if thinking_meta is not None:
                        thinking_meta["enabled"] = False
                else:
                    has_explicit_thinking_cfg = (
                        (enabled is True) or
                        (level is not None) or
                        (budget is not None) or
                        (include_thoughts is not None)
                    )
                    if has_explicit_thinking_cfg:
                        thinking_kwargs: Dict[str, Any] = {}

                        if budget is not None and budget > 0:
                            thinking_kwargs["thinking_budget"] = budget
                        elif level in level_budget_map:
                            thinking_kwargs["thinking_budget"] = level_budget_map[level]

                        if include_thoughts is not None:
                            thinking_kwargs["include_thoughts"] = include_thoughts
                        elif enabled is True:
                            thinking_kwargs["include_thoughts"] = True

                        # Gemini 2.5 Flash-Lite thinks only with a budget; include_thoughts
                        # alone is rejected (400). -1 is the dynamic budget on 2.5 models.
                        if ("thinking_budget" not in thinking_kwargs and "gemini-2.5" in model_lc
                                and (enabled is True or thinking_kwargs.get("include_thoughts"))):
                            thinking_kwargs["thinking_budget"] = -1

                        cfg["thinking_config"] = types.ThinkingConfig(**thinking_kwargs)
                        if thinking_meta is not None:
                            thinking_meta["enabled"] = True
                            thinking_meta["level"] = level if level in level_budget_map else None
                    elif thinking_meta is not None:
                        # Model defaults to its own thinking behavior; neither
                        # explicitly enabled nor disabled by config/override.
                        thinking_meta["enabled"] = None
        except ValueError as exc:
            if str(exc).startswith("Unsupported thinking level "):
                raise
        except Exception:
            # Never fail building config due to thinking support
            pass

        if system_message and not cached_content:
            cfg["system_instruction"] = system_message

        # We always parse function_call parts ourselves (see the streaming
        # accumulation logic below) rather than registering Python callables,
        # so the SDK's automatic function calling has nothing to execute.
        # Disabling it explicitly also suppresses the SDK's "Direct use of
        # AFC in Models.generate_content is not recommended" warning, which
        # otherwise fires on every direct generate_content call regardless
        # of whether tools are actually present.
        cfg["automatic_function_calling"] = types.AutomaticFunctionCallingConfig(disable=True)

        if tools and not cached_content:
            cfg.update(self._build_tools(tools))

        # Grounding via Google Search (per official docs)
        # https://ai.google.dev/gemini-api/docs/google-search
        # This uses safety-reviewed search augmentation when supported by the model.
        if use_search_grounding:
            try:
                # Enable Google Search tool per official docs
                gs = types.GoogleSearch()
                gs_tool = types.Tool(google_search=gs)
                if cfg.get("tools"):
                    cfg["tools"] = [*cfg["tools"], gs_tool]
                else:
                    cfg["tools"] = [gs_tool]
            except Exception:
                # Fail-soft: if SDK/version doesn't support it, ignore silently
                pass

        if structured_output is not None:
            # Use official structured output support
            # Clean the schema to remove additionalProperties which Gemini doesn't support
            # The SDK accepts either a Pydantic model or a JSON schema dict
            # We convert to dict and clean it for maximum compatibility
            try:
                json_schema = structured_output.model_json_schema()
            except AttributeError:
                # Fallback: if not a Pydantic model, assume it's already a dict
                json_schema = structured_output
                
            cleaned_schema = _clean_schema_for_gemini(json_schema)
            cfg = {
                **cfg,
                "response_mime_type": "application/json",
                "response_json_schema": cleaned_schema,
            }
        result = {"config": types.GenerateContentConfig(**cfg)}
        if cached_content:
            result["cached_content"] = cached_content
        return result

    def _build_tools(self, tools: Optional[List[Dict[str, Any]]]) -> Dict[str, Any]:
        """Build google.genai-compatible tools list.

        Accepts tools in OpenAI function-calling format and converts them into
        `google.genai.types.Tool(function_declarations=[...])` objects.
        Existing native Tool/callable/session objects are passed through.
        """
        if not tools:
            return {}

        from google.genai import types  # type: ignore

        normalized_tools: List[Any] = []

        for tool in tools:
            # Convert OpenAI function-call schema:
            # {"type":"function", "function": {"name":..., "description":..., "parameters": {...}}}
            if isinstance(tool, dict) and tool.get("type") == "function" and isinstance(tool.get("function"), dict):
                fn = tool.get("function", {})
                fn_name = fn.get("name")

                if not fn_name:
                    logger.warning("Skipping tool without function name in OpenAI schema")
                    continue

                schema = fn.get("parameters") or {"type": "object", "properties": {}}
                if isinstance(schema, dict):
                    schema = _clean_schema_for_gemini(schema)

                fn_decl_kwargs: Dict[str, Any] = {
                    "name": fn_name,
                    "parameters_json_schema": schema,
                }
                if fn.get("description"):
                    fn_decl_kwargs["description"] = fn.get("description")

                fn_decl = types.FunctionDeclaration(**fn_decl_kwargs)
                normalized_tools.append(types.Tool(function_declarations=[fn_decl]))
                continue

            # If already native google.genai Tool object, keep as-is.
            if isinstance(tool, types.Tool):
                normalized_tools.append(tool)
                continue

            # For callables, MCP sessions, or MCP tool objects accepted by SDK union,
            # pass through as-is and let SDK validate.
            normalized_tools.append(tool)

        return {"tools": normalized_tools} if normalized_tools else {}

    def _acquire_rate_limit(self) -> None:
        """Acquire the rate limiter slot.

        The provider's public interface is synchronous, but the RateLimiter is
        asyncio-based. This method handles the async rate limiter with proper
        timeout and thread-safety for both sync and async contexts.
        """
        try:
            import asyncio
            import concurrent.futures
            
            # Short timeout since rate limiting should be fast
            MAX_TIMEOUT = 5.0
            
            async def _acquire_with_timeout():
                """Acquire with timeout wrapper."""
                try:
                    await asyncio.wait_for(
                        self._rate_limiter.acquire(), 
                        timeout=MAX_TIMEOUT
                    )
                    return True
                except asyncio.TimeoutError:
                    logger.warning(
                        f"Rate limiter acquisition timed out after {MAX_TIMEOUT}s"
                    )
                    return False
            
            def _run_in_new_loop():
                """Run the async function in a new event loop."""
                return asyncio.run(_acquire_with_timeout())
            
            # Check if we're already in an async context.  A synchronous
            # caller can still reach this provider from a worker that has
            # previously used another event loop; in that case the limiter's
            # asyncio.Lock may reject asyncio.run() with a loop-binding
            # RuntimeError.  Throttling is best-effort, so do not let that
            # prevent the provider request (or delay fallback routing).
            try:
                loop = asyncio.get_running_loop()
                # We're in an async context - use thread executor
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                    future = executor.submit(_run_in_new_loop)
                    future.result(timeout=MAX_TIMEOUT + 1.0)
            except RuntimeError:
                # No running loop - standard case for sync calls
                try:
                    asyncio.run(_acquire_with_timeout())
                except RuntimeError as exc:
                    logger.debug(
                        "Rate limiter unavailable in current event-loop context; "
                        "proceeding without throttle (%s)",
                        exc,
                    )

        except Exception as e:
            # Never block the call due to rate limiter errors
            logger.warning(
                "Rate limiter acquisition failed; proceeding without throttle "
                "(%s: %s)",
                type(e).__name__,
                e,
            )

    def chat(
        self,
        *,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        structured_output: Optional[Type[BaseModel]] = None,
        system_message: Optional[str] = None,
        use_search_grounding: bool = False,
        thinking_enabled: Optional[bool] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Main chat interface with rate limiting and retry logic."""
        started = time.perf_counter()
        try:
            # Enforce model-specific RPM throttling before performing network call.
            self._acquire_rate_limit()
            
            cached_content = kwargs.get("cached_content")
            
            # Call the actual API with retry logic
            return self._chat_with_retry(
                messages=messages,
                tools=tools,
                structured_output=structured_output,
                system_message=system_message,
                use_search_grounding=use_search_grounding,
                thinking_enabled=thinking_enabled,
                cached_content=cached_content,
            )
        except Exception as e:  # pragma: no cover - network errors
            error_reason = classify_error(e)

            # A Vertex/GenAI exception can occur before a response object and
            # token metadata exist.  Still emit an error-status usage event so
            # monitoring and the fallback client can correlate the attempt.
            try:
                # Best-effort only (no _build_config precedence resolution ran
                # if the error occurred before/during it) -- good enough for a
                # failed-attempt trace.
                cfg_thinking = getattr(self.config, "thinking_config", None) or {}
                if not isinstance(cfg_thinking, dict):
                    cfg_thinking = {}
                err_thinking_enabled = (
                    thinking_enabled if thinking_enabled is not None
                    else bool(cfg_thinking.get("enabled")) if "enabled" in cfg_thinking
                    else getattr(self.config, "thinking_enabled", None)
                )
                err_thinking_level = cfg_thinking.get("level") if err_thinking_enabled else None
                call_id = log_llm_usage(
                    provider='google_genai', model=self.config.model,
                    latency_ms=(time.perf_counter() - started) * 1000,
                    structured=bool(structured_output), has_tools=bool(tools),
                    search_grounding=use_search_grounding,
                    thinking_enabled=err_thinking_enabled,
                    thinking_level=err_thinking_level,
                    response_format="structured" if structured_output is not None else "text",
                    host=(f'https://{self._location}-aiplatform.googleapis.com'
                          if self._is_vertex and self._location
                          else 'https://generativelanguage.googleapis.com'),
                    region=self._location,
                    metadata={'error_code': error_reason}, error=str(e),
                )
                failed_messages = list(messages)
                if system_message:
                    failed_messages.insert(0, {"role": "system", "content": system_message})
                capture_llm_payload(
                    call_id=call_id, provider='google_genai', model=self.config.model,
                    messages=failed_messages, metadata={'error_code': error_reason},
                    force_enabled=self.config.payload_capture,
                )
            except Exception:
                logger.exception('Could not log failed Google GenAI request')

            # Classify ServerError (503/504) and ClientError 499 CANCELLED as server-side
            # transient failures for clean logging (warning instead of full traceback).
            is_server_overload = False
            try:
                from google.genai import errors as genai_errors
                if isinstance(e, genai_errors.ServerError):
                    is_server_overload = True
                    if not error_reason or error_reason == "unknown":
                        error_reason = "server_error"
                elif isinstance(e, genai_errors.ClientError) and "499" in str(e):
                    # 499 CANCELLED: the server aborted the streaming call (transient)
                    is_server_overload = True
                    error_reason = "server_error"
                elif isinstance(e, genai_errors.ClientError) and "404" in str(e):
                    # 404 NOT_FOUND: wrong model name or no regional access — not a crash,
                    # log as a warning so the fallback chain can silently move on.
                    is_server_overload = True
                    error_reason = "configuration_error"
            except ImportError:
                pass

            # Detect missing/invalid Google credentials (service account file not found,
            # GOOGLE_APPLICATION_CREDENTIALS pointing to a non-existent path, etc.).
            # These are configuration errors, not crashes — log a clear actionable message.
            is_credentials_error = False
            try:
                import google.auth.exceptions as _google_auth_exc
                if isinstance(e, (_google_auth_exc.DefaultCredentialsError, _google_auth_exc.TransportError)):
                    is_credentials_error = True
                    error_reason = "credentials_error"
            except ImportError:
                pass
            # Fallback: detect by class name for environments where google-auth is vendored differently
            if not is_credentials_error and "credentialserror" in type(e).__name__.lower():
                is_credentials_error = True
                error_reason = "credentials_error"

            # Expected/recognized failures: log as warning without traceback.
            # Anything classify_error can name is a known operational failure
            # category, not a bug in this provider — only a genuinely
            # unclassified ("unknown") error warrants a full traceback.
            silent_reasons = (
                "rate_limit",
                "quota_exceeded",
                "server_error",
                "timeout",
                "connection_error",
                "configuration_error",
                "auth_error",
                "truncated_response",
            )
            if is_credentials_error:
                logger.warning(
                    f"genai.chat skipped — Google credentials not available: {e}. "
                    "Check GOOGLE_APPLICATION_CREDENTIALS or the service account file path.",
                    extra={"model": self.config.model, "error_reason": error_reason},
                )
            elif error_reason in silent_reasons or is_server_overload:
                logger.warning(
                    f"genai.chat unavailable ({error_reason}): {type(e).__name__}: {e}",
                    extra={"model": self.config.model, "error_reason": error_reason},
                )
            else:
                # Unexpected errors: log with full traceback for debugging
                is_retryable = isinstance(e, self._retry_config.retry_on_exceptions)
                if is_retryable:
                    logger.error(f"genai.chat failed after all retries: {type(e).__name__}: {e}")
                else:
                    logger.exception("genai.chat failed with non-retryable error")
            
            return {
                "error": str(e),
                "error_code": error_reason,
                "_usage_error_logged": True,
                "content": None,
                "structured": structured_output is not None,
                "tool_calls": [],
                "usage": {},
            }

    def _chat_with_retry(
        self,
        *,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        structured_output: Optional[Type[BaseModel]] = None,
        system_message: Optional[str] = None,
        use_search_grounding: bool = False,
        thinking_enabled: Optional[bool] = None,
        cached_content: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Core API call logic with retry decoration applied.
        
        Includes fallback for models that don't support native structured output.
        """
        
        # Check if we should use fallback JSON parsing upfront
        # This avoids wasting retries on known unsupported features
        use_fallback_json = structured_output is not None and not self._supports_json_mode()
        if use_fallback_json:
            logger.debug(
                f"Model {self.config.model} does not support native JSON mode, "
                "using fallback text-based JSON parsing"
            )
        
        @retry_handler(self._retry_config)
        def _make_api_call() -> Dict[str, Any]:
            nonlocal use_fallback_json
            # Minimal debug without leaking content
            logger.debug(
                "genai.chat start",
                extra={
                    "llm_provider": "gemini",
                    "model": self.config.model,
                    "msg_count": len(messages),
                    "has_tools": bool(tools),
                    "structured": bool(structured_output),
                    "cached_content": cached_content,
                },
            )
            # Extract system message from messages list when the caller passes it inline
            # (OpenAI-style) rather than as the explicit system_message kwarg.
            # This ensures system_instruction is always set for Gemini, whether the
            # caller uses the kwarg or the messages-list convention.
            effective_system_message = system_message
            if effective_system_message is None:
                inline_system = next(
                    (m.get("content", "") for m in messages if m.get("role") == "system"),
                    None,
                )
                if inline_system:
                    effective_system_message = inline_system

            # Determine if this is a single-turn text-only prompt
            # (only one user message, optional system, and string content).
            # Multimodal user content must go through _to_genai_messages so image/text
            # parts are converted to native GenAI parts.
            user_messages = [m for m in messages if m.get("role") == "user"]
            assistant_messages = [m for m in messages if m.get("role") == "assistant"]
            single_user_content = user_messages[0].get("content", "") if user_messages else ""
            is_single_turn_text_only = (
                len(user_messages) == 1
                and len(assistant_messages) == 0
                and len(messages) <= 2
                and isinstance(single_user_content, str)
                # The Google SDK warns that automatic function calling should
                # use Chat.send_message rather than Models.generate_content.
                # Route tool-enabled single turns through the chat path.
                and not tools
            )

            working_messages = messages
            thinking_meta: Dict[str, Any] = {}

            def _execute_call():
                nonlocal user_messages, working_messages, is_single_turn_text_only
                if use_fallback_json and structured_output:
                    working_messages = list(messages)
                    for i in range(len(working_messages) - 1, -1, -1):
                        if working_messages[i].get("role") == "user":
                            working_messages[i] = {
                                **working_messages[i],
                                "content": augment_prompt_for_json(
                                    working_messages[i].get("content", ""),
                                    structured_output
                                )
                            }
                            break
                    user_messages = [m for m in working_messages if m.get("role") == "user"]
                    is_single_turn_text_only = (
                        len(user_messages) == 1
                        and len(assistant_messages) == 0
                        and len(messages) <= 2
                        and isinstance(user_messages[0].get("content", ""), str)
                        and not tools
                    )

                if is_single_turn_text_only:
                    user_text = user_messages[0].get("content", "")
                    extra = self._build_config(
                        structured_output=structured_output if not use_fallback_json else None,
                        tools=tools,
                        system_message=effective_system_message,
                        use_search_grounding=use_search_grounding,
                        thinking_enabled_override=thinking_enabled,
                        cached_content=cached_content,
                        thinking_meta=thinking_meta,
                    )
                    start = time.perf_counter()
                    resp = self._client.models.generate_content(
                        model=self.config.model,
                        contents=user_text,
                        **extra,
                    )
                    lat = (time.perf_counter() - start) * 1000
                    return ([resp] if resp else []), lat
                else:
                    prompt = self._to_genai_messages(working_messages)
                    extra = self._build_config(
                        structured_output=structured_output if not use_fallback_json else None,
                        tools=tools,
                        system_message=effective_system_message,
                        use_search_grounding=use_search_grounding,
                        thinking_enabled_override=thinking_enabled,
                        cached_content=cached_content,
                        thinking_meta=thinking_meta,
                    )
                    chat = self._client.chats.create(model=self.config.model)
                    start = time.perf_counter()
                    try:
                        stream = chat.send_message_stream(prompt, **extra)  # type: ignore[arg-type]
                        chunks_list = list(stream) if stream else []
                    except (AttributeError, TypeError):
                        chunks_list = []

                    if not chunks_list:
                        resp = chat.send_message(prompt, **extra)
                        chunks_list = [resp] if resp else []

                    lat = (time.perf_counter() - start) * 1000
                    return chunks_list, lat

            try:
                chunks, latency_ms = _execute_call()
            except Exception as call_exc:
                err_msg = str(call_exc).lower()
                is_schema_err = (
                    structured_output is not None
                    and not use_fallback_json
                    and (
                        "schema" in err_msg
                        or "constraint" in err_msg
                        or "too many states" in err_msg
                        or "invalid_argument" in err_msg
                    )
                )
                if is_schema_err:
                    logger.warning(
                        "Google GenAI native structured schema rejected by API (%s); "
                        "falling back to prompt-augmented JSON mode",
                        call_exc,
                    )
                    use_fallback_json = True
                    chunks, latency_ms = _execute_call()
                else:
                    raise

            resp = chunks[-1] if chunks else None
            if not resp:
                raise RuntimeError("Empty response stream from Google GenAI")

            # Aggregate content from chunks
            # text: concatenate all chunks
            # usage: usually in last chunk
            # function_calls: accumulate from all chunks
            
            full_text = ""
            all_tool_calls: List[Dict[str, Any]] = []
            
            for chunk in chunks:
                # Accumulate text
                chunk_text = self._extract_text_from_response(chunk)
                if chunk_text:
                    full_text += chunk_text
                
                # Accumulate function calls
                if getattr(chunk, "function_calls", None):
                    for fc in chunk.function_calls:  # type: ignore[attr-defined]
                        all_tool_calls.append(
                            {
                                "id": fc.get("id") if isinstance(fc, dict) else None,
                                "function": {
                                    "name": fc.get("name") if isinstance(fc, dict) else getattr(fc, "name", ""),
                                    "arguments": fc.get("args") if isinstance(fc, dict) else getattr(fc, "args", {}),
                                },
                                "type": "function",
                            }
                        )

                # Streaming responses from google.genai often place function
                # calls in candidate content parts (part.function_call) rather
                # than chunk.function_calls. Parse both to maximize reliability.
                candidates = getattr(chunk, "candidates", []) or []
                for candidate in candidates:
                    content_obj = getattr(candidate, "content", None)
                    if not content_obj:
                        continue
                    parts = getattr(content_obj, "parts", []) or []
                    for part in parts:
                        function_call = getattr(part, "function_call", None)
                        if not function_call:
                            continue
                        fc_name = (
                            function_call.get("name")
                            if isinstance(function_call, dict)
                            else getattr(function_call, "name", "")
                        )
                        fc_args = (
                            function_call.get("args", {})
                            if isinstance(function_call, dict)
                            else getattr(function_call, "args", {})
                        )
                        if fc_name:
                            all_tool_calls.append(
                                {
                                    "id": None,
                                    "function": {
                                        "name": fc_name,
                                        "arguments": fc_args,
                                    },
                                    "type": "function",
                                }
                            )

            # Normalize to canonical dict format
            tool_calls = normalize_tool_calls(all_tool_calls)
            
            # Log service usage to OpenTelemetry/OpenSearch (replaces Langfuse tracing)
            try:
                usage_metadata = getattr(resp, "usage_metadata", None)
                input_tokens = None
                output_tokens = None
                thought_tokens = None
                total_tokens = None
                
                if usage_metadata is not None:
                    # usage_metadata is a GenerateContentResponseUsageMetadata object, not a dict
                    input_tokens = getattr(usage_metadata, "prompt_token_count", None)
                    output_tokens = getattr(usage_metadata, "candidates_token_count", None)
                    thought_tokens = getattr(usage_metadata, "thoughts_token_count", None)
                    total_tokens = getattr(usage_metadata, "total_token_count", None)

                # Google bills internal thinking at the output-token rate.
                if isinstance(thought_tokens, int):
                    output_tokens = (output_tokens if isinstance(output_tokens, int) else 0) + thought_tokens

                usage = {
                    "prompt_tokens": input_tokens,
                    "completion_tokens": output_tokens,
                    "thinking_tokens": thought_tokens,
                    "total_tokens": total_tokens,
                    **cache_token_counts(usage_metadata),
                }
                
                # Add trace metadata for observability (Langfuse - no-op when LANGFUSE_TRACING_ENABLED=false)
                add_trace_metadata({
                    "usage": usage,
                    "latency_ms": latency_ms,
                    "model": self.config.model,
                    "provider": "google_genai",
                    "host": (
                        f"https://{self._location}-aiplatform.googleapis.com"
                        if self._is_vertex and self._location
                        else "https://generativelanguage.googleapis.com"
                    ),
                    "region": self._location,
                })

                # Log to OTLP/OpenSearch via standard logger (independent of Langfuse)
                if structured_output is None:
                    response_format = "text"
                elif use_fallback_json:
                    response_format = "json"
                else:
                    response_format = "structured"
                call_id = log_llm_usage(
                    provider="google_genai",
                    model=self.config.model,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    total_tokens=total_tokens,
                    latency_ms=latency_ms,
                    structured=bool(structured_output and not use_fallback_json),
                    has_tools=bool(tools),
                    search_grounding=use_search_grounding,
                    thinking_enabled=thinking_meta.get("enabled"),
                    thinking_level=thinking_meta.get("level"),
                    response_format=response_format,
                    cached_tokens=usage.get("cached_tokens"),
                    host=(
                        f"https://{self._location}-aiplatform.googleapis.com"
                        if self._is_vertex and self._location
                        else "https://generativelanguage.googleapis.com"
                    ),
                    region=self._location,
                )
                capture_llm_payload(
                    call_id=call_id,
                    provider="google_genai",
                    model=self.config.model,
                    messages=messages,
                    response_text=full_text,
                    force_enabled=self.config.payload_capture,
                )
            except Exception as e:
                logger.warning(f"Failed to log usage metadata: {str(e)}")

            extracted_text = full_text
            
            # Handle structured output parsing if needed
            parsed_result = None

            if structured_output:
                if use_fallback_json:
                    # Fallback mode: parse JSON from text response.
                    # Use parse_structured_output which handles:
                    # 1. Markdown code-block wrappers (```json ... ```)
                    # 2. Schema-as-instance: model echoes JSON Schema structure
                    #    with actual values inside "properties" instead of a
                    #    plain instance (common in smaller/local Gemma models).
                    parsed_dict = parse_structured_output(extracted_text, structured_output)
                    if parsed_dict is not None:
                        try:
                            parsed_result = structured_output.model_validate(parsed_dict)
                        except Exception as e:
                            logger.warning(f"Failed to validate recovered JSON against schema: {e}")
                    else:
                        # Check whether the model returned its own JSON Schema definition
                        # instead of a filled instance (e.g. gemma-3-4b-it).  If so,
                        # clear extracted_text so callers never surface the schema JSON
                        # as an answer.
                        try:
                            raw_json = extract_json_from_text(extracted_text)
                            if isinstance(raw_json, dict) and _is_pydantic_schema_echo(
                                raw_json, structured_output
                            ):
                                logger.warning(
                                    "LLM returned its own schema definition instead of an "
                                    "answer for model %s; clearing response text",
                                    self.config.model,
                                )
                                extracted_text = ""
                            else:
                                logger.warning(
                                    "Failed to parse fallback JSON for model %s; "
                                    "will return unstructured text",
                                    self.config.model,
                                )
                        except Exception:
                            logger.warning(
                                "Failed to parse fallback JSON for model %s; "
                                "will return unstructured text",
                                self.config.model,
                            )
                else:
                    # Native mode: try to get parsed object from last chunk
                    # Usually present in resp.parsed if the model supports it
                    try:
                        parsed_result = getattr(resp, "parsed", None)
                        if parsed_result is None and extracted_text:
                            # Sometimes parsed is None but text contains JSON.
                            # Use parse_structured_output so the full fuzzy recovery
                            # pipeline applies (code blocks, schema-echo, schema-as-instance,
                            # key normalisation, nested dicts, Literal coercion).
                            parsed_dict = parse_structured_output(extracted_text, structured_output)
                            if parsed_dict is not None:
                                try:
                                    parsed_result = structured_output.model_validate(parsed_dict)
                                except Exception:
                                    pass
                            else:
                                # parse_structured_output exhausted all strategies.
                                # If the model returned its own schema definition,
                                # clear the text so it is never surfaced as an answer.
                                try:
                                    raw_json = extract_json_from_text(extracted_text)
                                    if isinstance(raw_json, dict) and _is_pydantic_schema_echo(
                                        raw_json, structured_output
                                    ):
                                        logger.warning(
                                            "LLM (native mode) returned its own schema definition "
                                            "for model %s; clearing response text",
                                            self.config.model,
                                        )
                                        extracted_text = ""
                                except Exception:
                                    pass
                    except Exception as e:
                        logger.warning(f"Failed to retrieve native parsed result: {e}")

            # A thought part is marked by a boolean; its text is in part.text.
            thought_text = None
            if self.config.thinking_enabled:
                thought_parts = []
                # iterate all chunks for thoughts
                for chunk in chunks:
                    candidates = getattr(chunk, "candidates", [])
                    if candidates and len(candidates) > 0:
                        content = getattr(candidates[0], "content", None)
                        if content:
                            parts = getattr(content, "parts", [])
                            for part in parts:
                                part_text = getattr(part, "text", None)
                                if getattr(part, "thought", None) is True and isinstance(part_text, str):
                                    thought_parts.append(part_text)
                
                if thought_parts:
                    thought_text = "\n".join(thought_parts)

            result = {
                "content": extracted_text,
                "role": "assistant",
                "tool_calls": tool_calls,
                "usage": usage,
                "model": self.config.model,
                "provider": "google_genai",
            }
            
            if thought_text:
                result["thought"] = thought_text
                result["thinking"] = thought_text

            if parsed_result:
                # Follow the standard core-lib provider contract:
                # - structured=True (boolean flag, not the object)
                # - content = model_dump() dict so callers read content, not structured
                # - text = raw LLM text for debugging/logging
                if hasattr(parsed_result, "model_dump"):
                    result["content"] = parsed_result.model_dump()
                elif isinstance(parsed_result, dict):
                    result["content"] = parsed_result
                elif hasattr(parsed_result, "dict"):
                    result["content"] = parsed_result.dict()
                else:
                    result["content"] = parsed_result
                result["structured"] = True
                result["text"] = extracted_text
                result["content_json"] = json.dumps(result["content"], ensure_ascii=False, default=str)
            else:
                result["structured"] = False

            return result

        # Make the API call (fallback already determined above)
        return _make_api_call()
