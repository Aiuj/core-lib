"""Service usage tracking for AI services (LLM, embeddings, OCR).

This module provides utilities to log detailed service usage metrics to OpenTelemetry/OpenSearch
without requiring Langfuse span management. All metrics are sent as structured log events that
can be queried and analyzed in OpenSearch dashboards.

Features:
- Track LLM usage: provider, model, input/output tokens, cost
- Track embedding usage: provider, model, input tokens/texts, dimensions, cost
- Track OCR usage: provider, model, pages/images processed, cost
- Automatic cost calculation based on known pricing
- No span management required - uses standard logging infrastructure
- Full integration with existing OTLP/OpenSearch logging

Usage:
    ```python
    from core_lib.tracing.service_usage import log_llm_usage, log_embedding_usage
    
    # In LLM provider after API call
    log_llm_usage(
        provider="openai",
        model="gpt-4",
        input_tokens=100,
        output_tokens=50,
        total_tokens=150,
        metadata={"user_id": "user-123"}
    )
    
    # In embedding provider after API call
    log_embedding_usage(
        provider="openai",
        model="text-embedding-3-small",
        input_tokens=500,
        num_texts=10,
        embedding_dim=1536
    )
    ```

The logs are sent to OpenSearch with structured attributes that enable queries like:
- Total tokens used per user/session/company
- Cost breakdown by service and model
- Usage trends over time
- Performance metrics (latency, tokens per second)
"""

import time
import uuid
from typing import Any, Dict, Optional
from enum import Enum
from contextvars import ContextVar

from .logger import get_module_logger
from .logging_context import get_current_logging_context
from .service_pricing import (
    get_embedding_pricing,
    get_llm_pricing,
    get_reranker_pricing,
)

logger = get_module_logger()

# Context variables for tracking purpose of LLM/embedding calls
_llm_purpose: ContextVar[Optional[str]] = ContextVar('llm_purpose', default=None)
_llm_usage_type: ContextVar[Optional[str]] = ContextVar('llm_usage_type', default=None)
_embedding_purpose: ContextVar[Optional[str]] = ContextVar('embedding_purpose', default=None)
_intelligence_level: ContextVar[Optional[int]] = ContextVar('intelligence_level', default=None)
_llm_selection_label: ContextVar[Optional[str]] = ContextVar('llm_selection_label', default=None)
_llm_selection_kind: ContextVar[Optional[str]] = ContextVar('llm_selection_kind', default=None)


def _merge_logging_context(event: Dict[str, Any]) -> None:
    """Put ambient identity/correlation data on usage events explicitly.

    Usage events provide ``extra_attrs`` themselves. Depending on a handler
    filter to merge the active context is fragile because a deployment can
    attach the OTLP handler without that filter. These attributes are needed
    for tenant filtering and user-thread grouping, so make the event complete
    before it reaches any logger or handler.
    """
    context = get_current_logging_context()
    mappings = {
        'process_id': 'process.id',
        'session_id': 'session.id',
        'user_id': 'user.id',
        'user_name': 'user.name',
        'company_id': 'organization.id',
        'company_name': 'organization.name',
        'project_id': 'rfx.project.id',
        'generation_id': 'rfx.generation.id',
        'operation': 'rfx.operation',
        'document_type': 'rfx.document.type',
    }
    for source, destination in mappings.items():
        value = context.get(source)
        if value not in (None, ''):
            event.setdefault(destination, value)


def set_llm_purpose(purpose: str) -> None:
    """Set the purpose for LLM calls in the current context.
    
    Args:
        purpose: What the LLM is being used for (e.g., "answer-generation", "grounding")
    """
    _llm_purpose.set(purpose)


def set_llm_usage_type(usage_type: str) -> None:
    """Set the usage type for LLM calls in the current context.
    
    Args:
        usage_type: How the LLM is being used (e.g., "chat", "vision", "classify", "extract")
    """
    _llm_usage_type.set(usage_type)


def set_embedding_purpose(purpose: str) -> None:
    """Set the purpose for embedding calls in the current context.
    
    Args:
        purpose: What embeddings are for (e.g., "query-search", "qa-storage")
    """
    _embedding_purpose.set(purpose)


def set_intelligence_level(level: int) -> None:
    """Set the intelligence level for LLM calls in the current context.
    
    Args:
        level: Intelligence level (0-10)
    """
    _intelligence_level.set(level)


def set_llm_selection(label: Optional[str], kind: Optional[str] = None) -> None:
    """Set fallback-selection context for the current LLM call.

    Args:
        label: Human-readable selected provider label, e.g. "Ministral-3 (Ollama) [standard] #3"
        kind: Selection kind, e.g. "selected" or "fallback"
    """
    _llm_selection_label.set(label)
    _llm_selection_kind.set(kind)


def clear_llm_selection() -> None:
    """Clear provider-selection metadata for direct (non-fallback) calls.

    Direct provider clients do not select a provider through
    ``FallbackLLMClient``.  Clearing this context prevents a previous
    fallback-routed call from being incorrectly attached to their usage log.
    """
    _llm_selection_label.set(None)
    _llm_selection_kind.set(None)


def clear_intelligence_level() -> None:
    """Clear the inherited intelligence level for an independently routed call."""
    _intelligence_level.set(None)


def clear_purposes() -> None:
    """Clear both LLM and embedding purposes from context."""
    _llm_purpose.set(None)
    _llm_usage_type.set(None)
    _embedding_purpose.set(None)
    _intelligence_level.set(None)
    _llm_selection_label.set(None)
    _llm_selection_kind.set(None)


class ServiceType(str, Enum):
    """Types of AI services tracked."""
    LLM = "llm"
    EMBEDDING = "embedding"
    OCR = "ocr"
    SEARCH = "search"


def calculate_llm_cost(
    provider: str,
    model: str,
    input_tokens: int,
    output_tokens: int,
) -> float:
    """Calculate cost for LLM usage.
    
    Args:
        provider: Provider name (e.g., "openai", "google-gemini")
        model: Model name
        input_tokens: Number of input tokens
        output_tokens: Number of output tokens
        
    Returns:
        Estimated cost in USD
    """
    pricing = get_llm_pricing(model)
    
    if pricing is None:
        # Unknown model, return 0 and log warning
        logger.debug(f"No pricing data for model: {model} (provider: {provider})")
        return 0.0
    
    input_cost = (input_tokens / 1000.0) * pricing["input"]
    output_cost = (output_tokens / 1000.0) * pricing["output"]
    return input_cost + output_cost


def calculate_embedding_cost(
    provider: str,
    model: str,
    input_tokens: int,
) -> float:
    """Calculate cost for embedding generation.
    
    Args:
        provider: Provider name (e.g., "openai", "infinity")
        model: Model name
        input_tokens: Number of input tokens
        
    Returns:
        Estimated cost in USD
    """
    price_per_1k = get_embedding_pricing(model)
    
    if price_per_1k is None:
        logger.debug(f"No pricing data for embedding model: {model} (provider: {provider})")
        return 0.0
    
    return (input_tokens / 1000.0) * price_per_1k


def calculate_reranker_cost(
    provider: str,
    model: str,
    input_tokens: int,
) -> float:
    """Calculate reranking cost from input tokens."""
    price_per_1k = get_reranker_pricing(model)
    if price_per_1k is None:
        logger.debug(f"No pricing data for reranker model: {model} (provider: {provider})")
        return 0.0
    return (input_tokens / 1000.0) * price_per_1k


def log_llm_usage(
    provider: str,
    model: str,
    input_tokens: Optional[int] = None,
    output_tokens: Optional[int] = None,
    total_tokens: Optional[int] = None,
    latency_ms: Optional[float] = None,
    structured: bool = False,
    has_tools: bool = False,
    search_grounding: bool = False,
    thinking_enabled: Optional[bool] = None,
    thinking_level: Optional[str] = None,
    response_format: Optional[str] = None,
    host: Optional[str] = None,
    region: Optional[str] = None,
    purpose: Optional[str] = None,
    usage_type: Optional[str] = None,
    intelligence_level: Optional[int] = None,
    metadata: Optional[Dict[str, Any]] = None,
    error: Optional[str] = None,
    cached_tokens: Optional[int] = None,
    cache_write_tokens: Optional[int] = None,
) -> str:
    """Log LLM usage to OpenTelemetry/OpenSearch.
    
    This function creates a structured log event with service usage metrics that
    can be queried in OpenSearch dashboards for cost analysis, performance monitoring,
    and usage trends.
    
    Args:
        provider: Provider name (e.g., "openai", "google-gemini", "ollama")
        model: Model name (e.g., "gpt-4", "gemini-1.5-pro")
        input_tokens: Number of input tokens (prompt)
        output_tokens: Number of output tokens (completion)
        total_tokens: Total tokens (input + output), computed if not provided
        latency_ms: Request latency in milliseconds
        structured: Whether structured output was requested
        has_tools: Whether tool/function calling was used
        search_grounding: Whether search grounding was enabled
        thinking_enabled: Whether thinking/reasoning mode was requested for this call.
                          Omit (None) when the provider/model has no notion of thinking
                          mode at all, rather than reporting it as disabled.
        thinking_level: Graduated reasoning-effort level actually sent to the provider
                        (e.g. "low"/"medium"/"high"), when the provider/model supports
                        one instead of (or in addition to) a plain on/off flag.
        response_format: Expected output format requested of the model -- "text",
                         "json", or "structured" (schema-bound). Defaults to
                         "structured" or "text" based on `structured` when omitted.
        host: Service host URL (e.g., "http://localhost:11434" for Ollama,
              "https://api.openai.com" for OpenAI)
        region: Cloud region where the request was processed (e.g., "us-central1"
                for Google Vertex AI, "eastus" for Azure OpenAI)
        purpose: What the LLM call is for (e.g., "answer-generation", "grounding", "translation")
        usage_type: How the LLM is being used (e.g., "chat", "vision", "classify", "extract")
        intelligence_level: Intelligence level requested (0-10)
        metadata: Additional context (user_id, session_id, etc.) - automatically
                 included from LoggingContext if set
        error: Error message if the request failed
        cached_tokens: Input tokens read from the provider's prompt cache, a part
                       of input_tokens. None when the provider does not report it.
                       The cost logged here is the list price: it does not
                       include the cache discount.
        cache_write_tokens: Input tokens written to the prompt cache, when reported

    Returns:
        A generated call_id (UUID4 string) identifying this usage event, so
        callers can correlate it with anything else keyed by the same id
        (e.g. a captured prompt/response payload in object storage).

    Example:
        ```python
        log_llm_usage(
            provider="openai",
            model="gpt-4",
            input_tokens=100,
            output_tokens=50,
            latency_ms=1500,
            metadata={"endpoint": "/api/chat"}
        )
        ```
    """
    call_id = str(uuid.uuid4())

    # Calculate total if not provided
    if total_tokens is None and input_tokens is not None and output_tokens is not None:
        total_tokens = input_tokens + output_tokens
    
    # Calculate cost (single field; avoid duplicate aliases)
    cost = 0.0
    if input_tokens is not None and output_tokens is not None:
        cost = calculate_llm_cost(provider, model, input_tokens, output_tokens)
    
    # Get purpose, usage_type and intelligence level from context if not explicitly provided
    effective_purpose = purpose or _llm_purpose.get()
    effective_usage_type = usage_type or _llm_usage_type.get()
    effective_intelligence_level = intelligence_level if intelligence_level is not None else _intelligence_level.get()
    effective_selection_label = _llm_selection_label.get()
    effective_selection_kind = _llm_selection_kind.get()
    
    # Build structured event
    event = {
        "service.type": ServiceType.LLM.value,
        "service.provider": provider,
        "service.model": model,
        "gen_ai.request.model": model,  # OpenTelemetry semantic convention
        "gen_ai.system": provider,
        "gen_ai.call_id": call_id,
        "gen_ai.usage.cost": round(cost, 6),
        "cost_usd": round(cost, 6),
    }
    
    if host:
        event["gen_ai.host"] = host
        event["server.address"] = host  # OTel semantic convention

    if region:
        event["cloud.region"] = region  # OTel semantic convention

    if effective_purpose:
        event["gen_ai.purpose"] = effective_purpose

    if effective_usage_type:
        event["gen_ai.usage_type"] = effective_usage_type
    
    if effective_intelligence_level is not None:
        event["gen_ai.intelligence_level"] = effective_intelligence_level

    if effective_selection_label:
        event["gen_ai.selection.label"] = effective_selection_label
    if effective_selection_kind:
        event["gen_ai.selection.kind"] = effective_selection_kind
    
    if input_tokens is not None:
        event["gen_ai.usage.input_tokens"] = input_tokens
        event["tokens.input"] = input_tokens

    if output_tokens is not None:
        event["gen_ai.usage.output_tokens"] = output_tokens
        event["tokens.output"] = output_tokens

    # OTel semantic convention names. Absent when the provider reports nothing.
    if cached_tokens is not None:
        event["gen_ai.usage.cache_read.input_tokens"] = cached_tokens
    if cache_write_tokens is not None:
        event["gen_ai.usage.cache_creation.input_tokens"] = cache_write_tokens

    if input_tokens is not None or output_tokens is not None:
        total_tokens = (input_tokens or 0) + (output_tokens or 0)
        event["tokens.total"] = total_tokens
        event["gen_ai.usage.total_tokens"] = total_tokens

    if total_tokens is not None:
        event["tokens.total"] = total_tokens
        event["gen_ai.usage.total_tokens"] = total_tokens
    
    if latency_ms is not None:
        event["gen_ai.response.latency_ms"] = latency_ms
        event["latency_ms"] = latency_ms
        # Calculate tokens per second if we have the data
        if total_tokens and latency_ms > 0:
            event["tokens_per_second"] = (total_tokens / latency_ms) * 1000
    
    # Feature flags - convert booleans to strings for OTLP compatibility
    event["features.structured_output"] = str(structured).lower()
    event["features.tools"] = str(has_tools).lower()
    event["features.search_grounding"] = str(search_grounding).lower()

    # Thinking/reasoning mode. Left absent (rather than false) when the
    # caller doesn't know/report it, so "no thinking support on this
    # provider" isn't confused with "thinking was explicitly turned off".
    if thinking_enabled is not None:
        event["gen_ai.request.thinking_enabled"] = str(thinking_enabled).lower()
    if thinking_level:
        event["gen_ai.request.thinking_level"] = thinking_level

    # Expected output format -- defaults from `structured` when the caller
    # doesn't distinguish a bare JSON-mode request from a schema-bound one.
    effective_response_format = response_format or ("structured" if structured else "text")
    event["gen_ai.request.response_format"] = effective_response_format

    # Add custom metadata
    if metadata:
        for key, value in metadata.items():
            # Avoid overwriting standard fields
            if key not in event:
                event[f"custom.{key}"] = value
    
    if error:
        event["error"] = error
        error_code = (metadata or {}).get("error_code")
        if error_code:
            # OpenSearch cannot map both scalar `error` and child `error.code`.
            event["error_code"] = error_code
        event["status"] = "error"
    else:
        event["status"] = "success"
    
    # Make tenant and trace correlation independent of handler/filter setup.
    _merge_logging_context(event)

    # Log as INFO level with extra_attrs. The OTLP handler sends this to
    # OpenSearch; context may also be merged by LoggingContextFilter.
    host_str = f" ({host})" if host else ""
    purpose_str = f" [{effective_purpose}]" if effective_purpose else ""
    usage_type_str = f" <{effective_usage_type}>" if effective_usage_type else ""
    iq_str = f" IQ{effective_intelligence_level}" if effective_intelligence_level is not None else ""
    if thinking_enabled:
        thinking_str = f" thinking={thinking_level}" if thinking_level else " thinking=on"
    elif thinking_enabled is False:
        thinking_str = " thinking=off"
    else:
        thinking_str = ""
    selection_str = ""
    if effective_selection_label:
        if effective_selection_kind:
            selection_str = f", {effective_selection_kind}={effective_selection_label}"
        else:
            selection_str = f", selected={effective_selection_label}"
    if input_tokens is not None or output_tokens is not None:
        token_summary = f"{total_tokens or 0} tokens ({input_tokens or 0} in/{output_tokens or 0} out)"
    else:
        token_summary = f"{total_tokens or 0} tokens"

    logger.info(
        f"LLM usage{purpose_str}{usage_type_str}: {provider}/{model}{host_str}{iq_str}{thinking_str} - "
        f"{token_summary}, ${cost:.6f}{selection_str} [{effective_response_format}]",
        extra={"extra_attrs": event}
    )

    return call_id


def log_embedding_usage(
    provider: str,
    model: str,
    input_tokens: Optional[int] = None,
    num_texts: Optional[int] = None,
    embedding_dim: Optional[int] = None,
    latency_ms: Optional[float] = None,
    host: Optional[str] = None,
    region: Optional[str] = None,
    purpose: Optional[str] = None,
    cost_override: Optional[float] = None,
    metadata: Optional[Dict[str, Any]] = None,
    error: Optional[str] = None,
) -> None:
    """Log embedding generation usage to OpenTelemetry/OpenSearch.
    
    Args:
        provider: Provider name (e.g., "openai", "infinity", "ollama")
        model: Model name (e.g., "text-embedding-3-small")
        input_tokens: Number of input tokens processed
        num_texts: Number of text chunks embedded
        embedding_dim: Embedding dimension
        latency_ms: Request latency in milliseconds
        host: Service host URL (e.g., "http://localhost:7997" for Infinity,
              "https://api.openai.com" for OpenAI)
        region: Cloud region where the request was processed (e.g., "us-central1"
                for Google Vertex AI, "eastus" for Azure OpenAI)
        purpose: What the embedding is for (e.g., "query-search", "qa-storage", "document-indexing")
        cost_override: Manual cost override (e.g. 0.0 for cached hits)
        metadata: Additional context
        error: Error message if the request failed
        
    Example:
        ```python
        log_embedding_usage(
            provider="openai",
            model="text-embedding-3-small",
            input_tokens=500,
            num_texts=10,
            embedding_dim=1536,
            latency_ms=250
        )
        ```
    """
    cost = 0.0
    if cost_override is not None:
        cost = cost_override
    elif input_tokens is not None:
        cost = calculate_embedding_cost(provider, model, input_tokens)
    
    # Get purpose from context if not explicitly provided
    effective_purpose = purpose or _embedding_purpose.get()
    
    event = {
        "service.type": ServiceType.EMBEDDING.value,
        "service.provider": provider,
        "service.model": model,
        "gen_ai.request.model": model,
        "gen_ai.system": provider,
        "cost_usd": round(cost, 6),  # Always include cost (0.0 if unknown)
    }
    
    if host:
        event["gen_ai.host"] = host

    if region:
        event["cloud.region"] = region  # OTel semantic convention

    if effective_purpose:
        event["embedding.purpose"] = effective_purpose
    
    if input_tokens is not None:
        event["tokens.input"] = input_tokens
        event["gen_ai.usage.input_tokens"] = input_tokens
    
    if num_texts is not None:
        event["embedding.num_texts"] = num_texts
    
    if embedding_dim is not None:
        event["embedding.dimension"] = embedding_dim
    
    if latency_ms is not None:
        event["latency_ms"] = latency_ms
        if num_texts and latency_ms > 0:
            event["texts_per_second"] = (num_texts / latency_ms) * 1000
    
    if metadata:
        for key, value in metadata.items():
            if key not in event:
                event[f"custom.{key}"] = value
    
    if error:
        event["error"] = error
        event["status"] = "error"
    else:
        event["status"] = "success"
    
    host_str = f" ({host})" if host else ""
    purpose_str = f" [{effective_purpose}]" if effective_purpose else ""
    
    message = (
        f"Embedding FAILED{purpose_str}: {provider}/{model}{host_str} - "
        f"{num_texts or 0} texts, {input_tokens or 0} tokens - Error: {error}"
        if error
        else f"Embedding usage{purpose_str}: {provider}/{model}{host_str} - "
        f"{num_texts or 0} texts, {input_tokens or 0} tokens, ${cost:.6f}"
    )
    # Keep embedding events on INFO so structured usage records are retained
    # by deployments whose log pipeline filters out ERROR messages.
    _merge_logging_context(event)
    logger.info(message, extra={"extra_attrs": event})


def log_reranker_usage(
    provider: str,
    model: str,
    num_documents: int,
    input_tokens: Optional[int] = None,
    output_tokens: Optional[int] = None,
    latency_ms: Optional[float] = None,
    host: Optional[str] = None,
    region: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    error: Optional[str] = None,
) -> None:
    """Log reranker usage to OpenTelemetry/OpenSearch.
    
    Args:
        provider: Provider name (e.g., "infinity", "cohere")
        model: Model name
        num_documents: Number of documents reranked
        input_tokens: Number of input tokens
        output_tokens: Number of output tokens
        latency_ms: Request latency in milliseconds
        host: Service host URL (e.g., "http://localhost:7997" for Infinity,
              "https://api.cohere.ai" for Cohere)
        region: Cloud region where the request was processed
        metadata: Additional context
        error: Error message if the request failed
    """
    cost = calculate_reranker_cost(provider, model, input_tokens) if input_tokens is not None else 0.0
    
    event = {
        "service.type": "reranker",
        "service.provider": provider,
        "service.model": model,
        "gen_ai.request.model": model,
        "gen_ai.system": provider,
        "reranker.num_documents": num_documents,
        "cost_usd": round(cost, 6),
    }
    
    if host:
        event["gen_ai.host"] = host
        event["server.address"] = host  # OTel semantic convention

    if region:
        event["cloud.region"] = region  # OTel semantic convention

    if input_tokens is not None:
        event["gen_ai.usage.input_tokens"] = input_tokens
        event["tokens.input"] = input_tokens

    if output_tokens is not None:
        event["gen_ai.usage.output_tokens"] = output_tokens
        event["tokens.output"] = output_tokens

    if latency_ms is not None:
        event["latency_ms"] = latency_ms
        if num_documents and latency_ms > 0:
            event["documents_per_second"] = (num_documents / latency_ms) * 1000
            
    if metadata:
        for key, value in metadata.items():
            if key not in event:
                event[f"custom.{key}"] = value
                
    if error:
        event["error"] = error
        event["status"] = "error"
    else:
        event["status"] = "success"
        
    host_str = f" ({host})" if host else ""
    region_str = f" [{region}]" if region else ""
    _merge_logging_context(event)
    logger.info(
        f"Reranker usage: {provider}/{model}{host_str}{region_str} - {num_documents} documents, ${cost:.6f}",
        extra={"extra_attrs": event}
    )


def log_ocr_usage(
    provider: str,
    model: str,
    num_pages: Optional[int] = None,
    num_images: Optional[int] = None,
    latency_ms: Optional[float] = None,
    cost_override: Optional[float] = None,
    metadata: Optional[Dict[str, Any]] = None,
    error: Optional[str] = None,
) -> None:
    """Log OCR usage to OpenTelemetry/OpenSearch.
    
    Args:
        provider: Provider name (e.g., "azure-di", "google-vision", "tesseract")
        model: Model/engine name
        num_pages: Number of pages processed
        num_images: Number of images processed
        latency_ms: Request latency in milliseconds
        cost_override: Manual cost if automatic calculation not available
        metadata: Additional context
        error: Error message if the request failed
        
    Example:
        ```python
        log_ocr_usage(
            provider="azure-di",
            model="prebuilt-read",
            num_pages=5,
            latency_ms=3000,
            cost_override=0.05
        )
        ```
    """
    event = {
        "service.type": ServiceType.OCR.value,
        "service.provider": provider,
        "service.model": model,
    }
    
    if num_pages is not None:
        event["ocr.num_pages"] = num_pages
    
    if num_images is not None:
        event["ocr.num_images"] = num_images
    
    if latency_ms is not None:
        event["latency_ms"] = latency_ms
        if num_pages and latency_ms > 0:
            event["pages_per_second"] = (num_pages / latency_ms) * 1000
    
    if cost_override is not None:
        event["cost_usd"] = round(cost_override, 6)
    
    if metadata:
        for key, value in metadata.items():
            if key not in event:
                event[f"custom.{key}"] = value
    
    if error:
        event["error"] = error
        event["status"] = "error"
    else:
        event["status"] = "success"
    
    cost_str = f"${cost_override:.6f}" if cost_override else "unknown cost"
    _merge_logging_context(event)
    logger.info(
        f"OCR usage: {provider}/{model} - {num_pages or 0} pages, {cost_str}",
        extra={"extra_attrs": event}
    )


def log_search_usage(
    provider: str,
    query: str,
    num_results: int,
    max_results: int,
    latency_ms: Optional[float] = None,
    cache_hit: bool = False,
    metadata: Optional[Dict[str, Any]] = None,
    error: Optional[str] = None,
) -> None:
    """Log search usage to OpenTelemetry/OpenSearch.
    
    This function creates a structured log event with search usage metrics that
    can be queried in OpenSearch dashboards for usage analysis and monitoring.
    
    Args:
        provider: Provider name (e.g., "duckduckgo", "serpapi", "tavily", "ollama")
        query: Search query string (truncated for privacy)
        num_results: Number of results returned
        max_results: Maximum results requested
        latency_ms: Request latency in milliseconds
        cache_hit: Whether results were served from cache
        metadata: Additional context (user_id, session_id, etc.)
        error: Error message if the request failed
        
    Example:
        ```python
        log_search_usage(
            provider="duckduckgo",
            query="python asyncio tutorial",
            num_results=10,
            max_results=10,
            latency_ms=350,
            cache_hit=False
        )
        ```
    """
    # Truncate query for privacy (keep first 100 chars)
    query_truncated = query[:100] if len(query) > 100 else query
    query_length = len(query)
    
    event = {
        "service.type": ServiceType.SEARCH.value,
        "service.provider": provider,
        "search.query_length": query_length,
        "search.num_results": num_results,
        "search.max_results": max_results,
        "search.cache_hit": str(cache_hit).lower(),
    }
    
    if latency_ms is not None:
        event["latency_ms"] = latency_ms
        if num_results and latency_ms > 0:
            event["results_per_second"] = (num_results / latency_ms) * 1000
    
    if metadata:
        for key, value in metadata.items():
            if key not in event:
                event[f"custom.{key}"] = value
    
    if error:
        event["error"] = error
        event["status"] = "error"
    else:
        event["status"] = "success"
    
    cache_str = " (cached)" if cache_hit else ""
    latency_str = f", {latency_ms:.0f}ms" if latency_ms else ""
    _merge_logging_context(event)
    logger.info(
        f"Search usage: {provider} - '{query_truncated}' -> {num_results}/{max_results} results{cache_str}{latency_str}",
        extra={"extra_attrs": event}
    )


__all__ = [
    "ServiceType",
    "log_llm_usage",
    "log_embedding_usage",
    "log_ocr_usage",
    "log_search_usage",
    "calculate_llm_cost",
    "calculate_embedding_cost",
    "calculate_reranker_cost",
]
