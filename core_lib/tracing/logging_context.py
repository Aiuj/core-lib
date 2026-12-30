"""Logging context manager for adding request metadata to log records.

This module provides a context manager and filter mechanism to inject
contextual information (user_id, session_id, company_id, etc.) from the
`from` parameter into all log records within a request scope.

This enables:
- Correlating logs across distributed systems using session_id
- Filtering logs by user, company, or session in observability dashboards
- Reconstructing complete request flows across multiple services
- Debugging user-specific or company-specific issues

Usage:
    ```python
    from core_lib.tracing import LoggingContext
    
    # In a FastAPI endpoint:
    @app.post("/api/endpoint")
    async def endpoint(from_: Optional[str] = Query(None, alias="from")):
        from_dict = parse_from(from_)
        
        with LoggingContext(from_dict):
            logger.info("Processing request")  # Automatically includes context
            # ... rest of endpoint logic
    ```

The context is stored in thread-local storage and automatically added
to all log records emitted within the context block.
"""

import json
import logging
import re
import threading
import uuid
from typing import Dict, Any, Optional, Union
from contextvars import ContextVar

# Thread-safe context storage using contextvars (works with asyncio)
_logging_context: ContextVar[Dict[str, Any]] = ContextVar('logging_context', default={})

# Names of the step running here. They never travel to another service, which
# names its own step (the request it handles, the job it runs).
_LOCAL_STEP_KEYS = ("task_name", "celery_task_name", "celery_task_id")

# Path segments that identify a record: UUIDs, long hex ids and numbers.
_ID_SEGMENT_RE = re.compile(r"^(?:\d+|[\w-]*[0-9a-f]{8}-?[0-9a-f]{4}-?[0-9a-f-]{8,}[\w-]*)$", re.IGNORECASE)


def request_task_name(method: str, path: str) -> str:
    """Name the sub-task that handles an HTTP request, e.g. ``GET /v1/jobs/{id}``.

    Record ids are collapsed, so repeated calls (such as status polls) share one name.
    """
    segments = ("{id}" if _ID_SEGMENT_RE.match(part) else part for part in path.split("/"))
    return f"{method} {'/'.join(segments)}"


def build_from_metadata(
    from_: Optional[Union[str, Dict[str, Any]]] = None,
    app_name: str = "core-lib",
    app_version: str = "1.0.0",
) -> Optional[str]:
    """Build the 'from' parameter JSON for outbound cross-service API calls.

    Merges the active thread/task LoggingContext (which holds process_id,
    session_id, user_id, company_id, intelligence_level, etc.) with any
    explicit incoming `from_` parameter, and appends `app_name` / `app_version`
    to the service call chain without duplication.

    Args:
        from_: Optional incoming from parameter (JSON string, dict, or None)
        app_name: Name of the calling service (e.g. "Agent-RFx")
        app_version: Version of the calling service (e.g. "1.0.0")

    Returns:
        JSON string containing the merged context and updated app call chain.
    """
    from_data: Dict[str, Any] = {}

    # 1. Start with active logging context if available
    ctx = get_current_logging_context()
    if ctx:
        from_data.update(ctx)

    # 2. Parse and merge incoming from_ if provided
    if from_ is not None:
        if isinstance(from_, str):
            try:
                parsed = json.loads(from_)
                if isinstance(parsed, dict):
                    from_data.update(parsed)
            except Exception:
                pass
        elif isinstance(from_, dict):
            from_data.update(from_)

    for key in _LOCAL_STEP_KEYS:
        from_data.pop(key, None)

    # 3. Append app_name to the call chain
    existing_app_name = from_data.get("app_name", "")
    if existing_app_name:
        if app_name not in existing_app_name:
            from_data["app_name"] = f"{existing_app_name} > {app_name}"
    else:
        from_data["app_name"] = app_name

    # 4. Update app_version to reflect the current service version
    existing_app_version = from_data.get("app_version", "")
    if existing_app_version:
        if app_version not in existing_app_version:
            from_data["app_version"] = f"{existing_app_version} > {app_version}"
    else:
        from_data["app_version"] = app_version

    return json.dumps(from_data)


def generate_process_id() -> str:
    """Generate a unique process ID for correlating logs within a single task.

    A process_id identifies all log records produced while carrying out one
    task -- e.g. ingesting one document, processing one RFx, answering one
    question -- which may itself involve several API calls, background jobs,
    or MCP tool invocations across multiple services. Unlike session_id
    (client-provided, scoped to one user session and spanning many tasks),
    process_id is generated once at the origin of a task and should be
    forwarded unchanged by every hop that continues the same task (see
    ``FromContextMiddleware``, which preserves a valid inbound process_id
    instead of regenerating one on every request).

    Returns:
        A UUID4 string, e.g. ``"a1b2c3d4-e5f6-7890-abcd-ef1234567890"``.
    
    Example::
    
        pid = generate_process_id()
        with LoggingContext({"process_id": pid, **from_dict}):
            logger.info("Start")   # includes process.id in every record
    """
    return str(uuid.uuid4())


def parse_from(from_: str | dict | None) -> dict:
    """Parse the 'from' metadata parameter into a dictionary.
    
    The 'from' parameter contains request context metadata like user_id,
    session_id, company_id, etc. It can be:
    - A JSON string to be parsed
    - A dictionary (already parsed)
    - None (returns empty dict)
    
    Args:
        from_: JSON string, dictionary, or None
        
    Returns:
        Dictionary of metadata fields. Empty dict if parsing fails or from_ is None.
        
    Example:
        ```python
        from_dict = parse_from('{"user_id": "123", "session_id": "abc"}')
        # Returns: {"user_id": "123", "session_id": "abc"}
        
        with LoggingContext(from_dict):
            logger.info("Request processing")  # Includes user.id and session.id
        ```
    """
    from_dict = None
    if from_:
        try:
            if isinstance(from_, str):
                # If from_ is a string, try to parse it as JSON
                from_dict = json.loads(from_)
            elif isinstance(from_, dict):
                # If from_ is already a dict, use it directly
                from_dict = from_
            else:
                raise ValueError("from_ must be a JSON string or a dictionary.")
        except Exception:
            from_dict = None
    return from_dict or {}


class LoggingContextFilter(logging.Filter):
    """Logging filter that adds contextual metadata to log records.
    
    This filter reads from the current logging context and adds fields
    like user_id, session_id, company_id to the log record's extra_attrs,
    which are then sent to observability systems (OTLP, OVH LDP, etc.).
    
    The filter should be added to the root logger during setup_logging().
    """
    
    def filter(self, record: logging.LogRecord) -> bool:
        """Add context metadata to the log record.
        
        Args:
            record: The log record to enhance
            
        Returns:
            True (always pass the record through)
        """
        # Get current context
        context = _logging_context.get()
        
        if context:
            # Add context to extra_attrs for OTLP handler
            if not hasattr(record, 'extra_attrs'):
                record.extra_attrs = {}
            
            # Map from_ fields to OpenTelemetry semantic conventions
            # See: https://opentelemetry.io/docs/specs/semconv/
            
            if 'process_id' in context and context['process_id']:
                record.extra_attrs['process.id'] = context['process_id']
            
            if 'session_id' in context and context['session_id']:
                record.extra_attrs['session.id'] = context['session_id']
            
            if 'user_id' in context and context['user_id']:
                record.extra_attrs['user.id'] = context['user_id']
            
            if 'user_name' in context and context['user_name']:
                record.extra_attrs['user.name'] = context['user_name']
            
            if 'company_id' in context and context['company_id']:
                record.extra_attrs['organization.id'] = context['company_id']
            
            if 'company_name' in context and context['company_name']:
                record.extra_attrs['organization.name'] = context['company_name']
            
            if 'app_name' in context and context['app_name']:
                record.extra_attrs['client.app.name'] = context['app_name']
            
            if 'app_version' in context and context['app_version']:
                record.extra_attrs['client.app.version'] = context['app_version']
            
            if 'model_name' in context and context['model_name']:
                record.extra_attrs['gen_ai.request.model'] = context['model_name']
            
            if 'intelligence_level' in context and context['intelligence_level'] is not None:
                record.extra_attrs['intelligence.level'] = context['intelligence_level']

            # The business record being worked on, and the queued job doing
            # it: one search on either follows the work across services.
            if context.get('entity_uid'):
                record.extra_attrs['entity.uid'] = context['entity_uid']

            if context.get('job_id'):
                record.extra_attrs['job.id'] = context['job_id']

            # The sub-task inside the process: an HTTP request, a queued job,
            # a Celery task or a named step. Set automatically at those
            # boundaries; ``LoggingContext({"task_name": ...})`` refines it.
            task_name = context.get('task_name') or context.get('celery_task_name')
            if task_name:
                record.extra_attrs['task.name'] = task_name

            # RFx project work is asynchronous.  Preserve its durable business
            # identifiers so a user-action event, the worker logs, and each
            # provider call can be inspected as one trace in the dashboard.
            if 'project_id' in context and context['project_id']:
                record.extra_attrs['rfx.project.id'] = context['project_id']

            if 'generation_id' in context and context['generation_id']:
                record.extra_attrs['rfx.generation.id'] = context['generation_id']

            if 'operation' in context and context['operation']:
                record.extra_attrs['rfx.operation'] = context['operation']

            if 'document_type' in context and context['document_type']:
                record.extra_attrs['rfx.document.type'] = context['document_type']

            # Where the action came from - the product UI ("app"), an AI agent
            # over MCP ("mcp") or the REST API ("api") - and, for an agent,
            # which one. Forwarded unchanged through ``from`` so downstream
            # services tag their usage events with the original origin.
            if 'usage_origin' in context and context['usage_origin']:
                record.extra_attrs['usage.origin'] = context['usage_origin']

            if 'usage_agent' in context and context['usage_agent']:
                record.extra_attrs['usage.agent'] = context['usage_agent']

            if 'celery_task_id' in context and context['celery_task_id']:
                record.extra_attrs['celery.task_id'] = context['celery_task_id']

            if 'celery_task_name' in context and context['celery_task_name']:
                record.extra_attrs['celery.task_name'] = context['celery_task_name']
        
        return True


class LoggingContext:
    """Context manager for setting logging context metadata.
    
    Use this to wrap request handlers and automatically inject
    user_id, session_id, company_id, etc. into all log records.
    
    Example:
        ```python
        from_dict = {"session_id": "123", "user_id": "user-456", "company_id": "comp-789"}
        
        with LoggingContext(from_dict):
            logger.info("Processing request")
            # Log will include session.id=123, user.id=user-456, organization.id=comp-789
        ```
    
    Supports nesting - inner contexts extend outer contexts.
    Thread-safe and async-safe (uses contextvars).
    """
    
    def __init__(self, context: Optional[Dict[str, Any]] = None):
        """Initialize the logging context.
        
        Args:
            context: Dictionary of metadata to add to logs.
                    Typically parsed from the `from` parameter.
                    Common keys: session_id, user_id, company_id, user_name,
                               company_name, app_name, app_version, model_name,
                               intelligence_level
        """
        self.context = context or {}
        self.token = None
        self.previous_context = None
    
    def __enter__(self):
        """Enter the context and set logging metadata."""
        # Get current context (may be empty or from outer context)
        self.previous_context = _logging_context.get().copy()
        
        # Merge new context with previous (new context takes precedence)
        merged_context = {**self.previous_context, **self.context}
        
        # Set the new context
        self.token = _logging_context.set(merged_context)
        
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Exit the context and restore previous logging metadata."""
        if self.token is not None:
            _logging_context.reset(self.token)
        return False  # Don't suppress exceptions


def get_current_logging_context() -> Dict[str, Any]:
    """Get the current logging context metadata.
    
    Returns:
        Dictionary of current context metadata
    """
    return _logging_context.get().copy()


def set_logging_context(**kwargs):
    """Update the current logging context with additional metadata.
    
    This adds to or updates the current context without replacing it entirely.
    Useful for adding metadata at different points in request processing.
    
    Args:
        **kwargs: Key-value pairs to add to context
        
    Example:
        ```python
        set_logging_context(user_id="user-123", session_id="session-456")
        logger.info("User logged in")  # Includes user.id and session.id
        ```
    """
    current = _logging_context.get().copy()
    current.update(kwargs)
    _logging_context.set(current)


def clear_logging_context():
    """Clear all logging context metadata.
    
    Useful for cleanup or testing.
    """
    _logging_context.set({})


# Convenience function to install the filter
def install_logging_context_filter(logger: Optional[logging.Logger] = None):
    """Install the logging context filter on all handlers.
    
    This is automatically called by setup_logging() if context filtering is enabled.
    
    IMPORTANT: Filters must be added to HANDLERS, not loggers, to ensure they
    are applied to all log records from child loggers. Filters on loggers only
    apply to records from that specific logger, not child loggers.
    
    Args:
        logger: Logger whose handlers will get the filter. If None, uses root logger.
    """
    if logger is None:
        logger = logging.getLogger()
    
    # Add filter to all handlers
    context_filter = LoggingContextFilter()

    # A logger-level filter is also needed for records that propagate to a
    # handler installed later (for example pytest's capture handler).  Handler
    # filters remain in place for records emitted by child loggers.
    if not any(isinstance(f, LoggingContextFilter) for f in logger.filters):
        logger.addFilter(context_filter)
    
    for handler in logger.handlers:
        # Check if filter already installed on this handler
        if any(isinstance(f, LoggingContextFilter) for f in handler.filters):
            continue  # Already installed on this handler
        
        handler.addFilter(context_filter)


__all__ = [
    'build_from_metadata',
    'LoggingContext',
    'LoggingContextFilter',
    'generate_process_id',
    'get_current_logging_context',
    'set_logging_context',
    'clear_logging_context',
    'install_logging_context_filter',
    'parse_from',
    'request_task_name',
]
