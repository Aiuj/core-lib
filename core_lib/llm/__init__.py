"""LLM module for core-lib.

This module provides abstractions for working with different LLM providers
including Google Gemini, OpenAI, Azure OpenAI, and local Ollama APIs.

The module now features a simplified factory-based approach for creating LLM clients:

Example:
    # Simplest usage - auto-detect from environment
    from core_lib.llm import create_llm_client
    client = create_llm_client()
    
    # With specific provider and settings
    client = create_llm_client(provider="openai", model="gpt-4", temperature=0.2)
    
    # Using the factory class directly
    from core_lib.llm import LLMFactory
    client = LLMFactory.create(provider="gemini", model="gemini-pro")
"""

from .llm_config import LLMConfig, GeminiConfig, OllamaConfig, OpenAIConfig
from .llm_client import LLMClient
from .providers.azure_openai_provider import AzureOpenAIConfig
from .providers.mistral_provider import MistralConfig
from .factory import (
    LLMFactory,
    create_llm_client,
    create_client_from_env,
    create_gemini_client,
    create_ollama_client,
    create_openai_client,
    create_azure_openai_client,
    create_openai_compatible_client,
    create_openai_responses_client,
    create_alibaba_client,
    create_openrouter_client,
    create_mistral_client,
)
from .providers.openai_responses_provider import OpenAIResponsesConfig
from .prompt_cache import current_prompt_cache_key, prompt_cache_key
from .provider_registry import ProviderConfig, ProviderRegistry, substitute_env_vars
from .decision_client import Choice, Noul, Score, DecisionClient, DecisionError, create_decision_client
from .provider_health import (
    ProviderHealthTracker,
    HealthStatus,
    get_health_tracker,
    reset_health_tracker,
    classify_error,
    DEFAULT_UNHEALTHY_TTL,
    FAILURE_TTL_MAP,
)
from .fallback_client import (
    FallbackLLMClient,
    FallbackResult,
    LLMCallError,
    create_fallback_llm_client,
    create_escalation_llm_client,
)
from .startup_preflight import (
    StartupValidationSummary,
    get_cached_llm_provider_registry,
    reset_cached_llm_provider_registry,
    warm_llm_provider_registry,
    run_llm_startup_preflight,
    ProviderHealthResult,
    check_llm_providers_health,
    ConnectivityResult,
    check_llm_connectivity,
    DEFAULT_LLM_HEALTH_CHECK_MAX_LATENCY_MS,
    get_llm_health_check_max_latency_ms,
)
from .json_parser import clean_and_parse_json_response

# LangChain adapter - optional import (requires langchain-core)
try:
    from .langchain_adapter import (
        CoreLibChatModel,
        create_langchain_model,
        create_langchain_model_with_fallback,
    )
    _LANGCHAIN_AVAILABLE = True
except ImportError:
    CoreLibChatModel = None  # type: ignore
    create_langchain_model = None  # type: ignore
    create_langchain_model_with_fallback = None  # type: ignore
    _LANGCHAIN_AVAILABLE = False

__all__ = [
    "Choice", "Noul", "Score", "DecisionClient", "DecisionError", "create_decision_client",
    # Core classes
    "LLMConfig", 
    "GeminiConfig",
    "OllamaConfig",
    "OpenAIConfig",
    "AzureOpenAIConfig",
    "OpenAIResponsesConfig",
    "MistralConfig",
    "LLMClient",
    
    # Fallback client (automatic provider failover)
    "FallbackLLMClient",
    "create_escalation_llm_client",
    "FallbackResult",
    "LLMCallError",
    "create_fallback_llm_client",
    "StartupValidationSummary",
    "get_cached_llm_provider_registry",
    "reset_cached_llm_provider_registry",
    "warm_llm_provider_registry",
    "run_llm_startup_preflight",
    "ProviderHealthResult",
    "check_llm_providers_health",
    "DEFAULT_LLM_HEALTH_CHECK_MAX_LATENCY_MS",
    "get_llm_health_check_max_latency_ms",
    
    # Provider registry (multi-provider configuration)
    "ProviderConfig",
    "ProviderRegistry",
    "substitute_env_vars",
    
    # Provider health tracking (intelligent fallback)
    "ProviderHealthTracker",
    "HealthStatus",
    "get_health_tracker",
    "reset_health_tracker",
    "classify_error",
    "DEFAULT_UNHEALTHY_TTL",
    "FAILURE_TTL_MAP",
    
    # Factory class
    "LLMFactory",
    
    # Main convenience functions
    "create_llm_client",
    "create_client_from_env",
    
    # Provider-specific functions (backward compatibility)
    "create_gemini_client",
    "create_ollama_client",
    "create_openai_client",
    "create_azure_openai_client",
    "create_openai_compatible_client",
    "create_openai_responses_client",
    "create_alibaba_client",
    "create_openrouter_client",
    "create_mistral_client",
    
    # LangChain adapter (optional - requires langchain-core)
    "CoreLibChatModel",
    "create_langchain_model",
    "create_langchain_model_with_fallback",
    
    # Utilities
    "clean_and_parse_json_response"
]
