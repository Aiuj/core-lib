"""FastAPI middleware utilities for tracing and logging context."""

import logging
from typing import Any, Optional, Callable
from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware

from ..tracing.logging_context import LoggingContext, generate_process_id, request_task_name
from .. import parse_from

_logger = logging.getLogger(__name__)

# Paths that are excluded from request logging to reduce noise
_SILENT_PATHS = frozenset({
    "/health", "/healthz", "/ready", "/readiness", "/liveness",
    "/metrics", "/favicon.ico",
    "/docs", "/redoc", "/openapi.json",
})


class FromContextMiddleware(BaseHTTPMiddleware):
    """Middleware to inject 'from' context into logging and tracing for every request.
    
    This middleware:
    1. Parses the 'from' query parameter (JSON or key=value pairs)
    2. Pushes it into LoggingContext so all log records include these fields
    3. Adds it to tracing metadata
    4. Stores it on request.state for handlers to access
    
    The 'from' parameter enables request traceability by allowing clients to pass
    contextual information (user_id, session_id, request_id, etc.) that gets
    automatically injected into all logs and traces for that request.
    
    Example:
        ```python
        from fastapi import FastAPI
        from core_lib.api_utils.fastapi_middleware import FromContextMiddleware
        
        app = FastAPI()
        app.add_middleware(FromContextMiddleware, tracing_client=tracing_client)
        ```
    
    Query parameter format:
        - JSON: ?from={"user_id":"123","session_id":"abc"}
        - Key-value pairs: ?from=user_id:123,session_id:abc
    """
    
    def __init__(
        self,
        app,
        tracing_client: Optional[Any] = None,
        log_silent_paths: bool = False,
    ):
        """Initialize the middleware.
        
        Args:
            app: The FastAPI application
            tracing_client: Optional tracing client with add_metadata() method
            log_silent_paths: Emit method/URL logs for health and documentation
                endpoints that are normally suppressed
        """
        super().__init__(app)
        self.tracing_client = tracing_client
        self.log_silent_paths = log_silent_paths
    
    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        """Process the request and inject 'from' context.

        Ensures a ``process_id`` is present for the duration of this request so
        that all log records emitted while handling it can be correlated.
        ``process_id`` identifies one task, which may span multiple HTTP hops
        (e.g. saas-admin calling agent-rfx calling mcp-doc-qa for the same
        logical operation): if the caller already supplied one in the ``from``
        context, it is preserved; only requests with no inbound process_id get
        a freshly generated one here.

        Args:
            request: The incoming request
            call_next: The next middleware/handler in the chain
            
        Returns:
            The response from the handler
        """
        from_raw = request.query_params.get("from")
        from_dict = parse_from(from_raw)

        # process_id identifies one task/operation. If the caller already
        # supplied a valid one (e.g. forwarded from an upstream service handling the
        # same logical task), preserve it instead of overwriting it, so a
        # single task spanning multiple HTTP hops keeps one process_id.
        inbound_pid = from_dict.get("process_id")
        if isinstance(inbound_pid, str) and inbound_pid.strip():
            process_id = inbound_pid.strip()
        else:
            process_id = generate_process_id()
        from_dict["process_id"] = process_id
        from_dict["task_name"] = request_task_name(request.method, request.url.path)

        # Extract intelligence_level from query params if present
        intelligence_level_raw = request.query_params.get("intelligence_level")
        if intelligence_level_raw is not None:
            try:
                # Parse as integer and validate range (0-10)
                intelligence_level = int(intelligence_level_raw)
                if 0 <= intelligence_level <= 10:
                    from_dict['intelligence_level'] = intelligence_level
            except (ValueError, TypeError):
                # Ignore invalid intelligence_level values
                pass

        # Attach to request state for downstream usage
        try:
            request.state.from_dict = from_dict  # type: ignore[attr-defined]
        except Exception:
            pass

        try:
            # Use LoggingContext to inject fields into all log records
            with LoggingContext(from_dict):
                # Add to tracing metadata if tracing client is available
                if self.tracing_client and from_dict:
                    self.tracing_client.add_metadata(metadata=from_dict)

                if self.log_silent_paths or request.url.path not in _SILENT_PATHS:
                    _logger.info("%s %s", request.method, str(request.url))

                response = await call_next(request)
            
            # Return the process_id in a response header for client correlation
            response.headers["X-Process-ID"] = process_id
            return response
        except Exception:
            # Ensure exceptions propagate while still enriching any emitted logs
            raise


async def inject_from_logging_context(
    request: Request,
    call_next: Callable,
    tracing_client: Optional[Any] = None,
    log_silent_paths: bool = False,
):
    """Standalone middleware function to inject 'from' context into logging/tracing.
    
    This is a functional alternative to FromContextMiddleware that can be used
    with @app.middleware("http") decorator.
    
    Parses the query param 'from' (JSON or key=value pairs), converts to dict,
    pushes it into core-lib's LoggingContext so all log records in this
    request include the fields, and adds it to tracing metadata. Also stores
    it on request.state for handlers that want to reuse it.
    
    Additionally extracts 'intelligence_level' from query params if present and
    adds it to the logging context for observability.
    
    Args:
        request: The incoming request
        call_next: The next middleware/handler in the chain
        tracing_client: Optional tracing client with add_metadata() method
        log_silent_paths: Emit method/URL logs for health and documentation
            endpoints that are normally suppressed
        
    Returns:
        The response from the handler
        
    Example:
        ```python
        from fastapi import FastAPI, Request
        from core_lib.api_utils.fastapi_middleware import inject_from_logging_context
        from core_lib.tracing import setup_tracing
        
        app = FastAPI()
        tracing_client = setup_tracing(name="my-app")
        
        @app.middleware("http")
        async def add_from_context(request: Request, call_next):
            return await inject_from_logging_context(request, call_next, tracing_client)
        ```
    """
    from_raw = request.query_params.get("from")
    from_dict = parse_from(from_raw)

    # process_id identifies one task/operation. If the caller already
    # supplied a valid one (e.g. forwarded from an upstream service handling the
    # same logical task), preserve it instead of overwriting it, so a
    # single task spanning multiple HTTP hops keeps one process_id.
    inbound_pid = from_dict.get("process_id")
    if isinstance(inbound_pid, str) and inbound_pid.strip():
        process_id = inbound_pid.strip()
    else:
        process_id = generate_process_id()
    from_dict["process_id"] = process_id
    from_dict["task_name"] = request_task_name(request.method, request.url.path)

    # Extract intelligence_level from query params if present
    intelligence_level_raw = request.query_params.get("intelligence_level")
    if intelligence_level_raw is not None:
        try:
            # Parse as integer and validate range (0-10)
            intelligence_level = int(intelligence_level_raw)
            if 0 <= intelligence_level <= 10:
                from_dict['intelligence_level'] = intelligence_level
        except (ValueError, TypeError):
            # Ignore invalid intelligence_level values
            pass

    # Attach to request state for downstream usage
    try:
        request.state.from_dict = from_dict  # type: ignore[attr-defined]
    except Exception:
        pass

    try:
        with LoggingContext(from_dict):
            if tracing_client and from_dict:
                tracing_client.add_metadata(metadata=from_dict)

            if log_silent_paths or request.url.path not in _SILENT_PATHS:
                _logger.info("%s %s", request.method, str(request.url))

            response = await call_next(request)
        
        # Return the process_id in a response header for client correlation
        response.headers["X-Process-ID"] = process_id
        return response
    except Exception:
        # Ensure exceptions propagate while still enriching any emitted logs
        raise
