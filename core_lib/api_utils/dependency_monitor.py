"""Degraded mode: keep serving while a critical dependency is down.

A service that cannot reach its database (or search engine, queue, downstream
API) at startup should still start: it answers its health endpoints, reports
which dependency is missing, and answers requests that need it with a
retryable ``503`` until the dependency comes back.

:class:`DependencyMonitor` probes registered dependencies from a background
thread: quickly while one is down (``retry_interval``), slowly while it is up
(``interval``).  It logs each outage and recovery, and can run a hook when a
dependency becomes available (for example to create a database schema that
could not be created at startup).

:func:`install_degraded_mode` puts a gate in front of a FastAPI/Starlette app
that answers ``503`` with ``Retry-After`` for routes whose dependencies are
known to be down, so requests fail fast instead of waiting on connection
timeouts.  :func:`add_dependency_health_routes` adds a liveness route (always
``200``, reporting the dependencies) and a readiness route (``503`` while a
critical dependency is down).

Example::

    monitor = DependencyMonitor("doc-qa")
    monitor.add("postgres", lambda: db.ping())
    monitor.add("cache", lambda: cache.ping(), critical=False)

    @asynccontextmanager
    async def lifespan(app):
        monitor.start()
        yield
        monitor.stop()

    install_degraded_mode(app, monitor, route_requirements={"/v1/jobs": ["job_queue"]})
"""

from __future__ import annotations

import errno
import logging
import os
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import (
    Any,
)

logger = logging.getLogger(__name__)

#: A check returns ``True``/``False``, a dict with a ``healthy`` key (other keys
#: are kept as details), or ``None`` (counts as healthy).  Raising counts as a
#: failure, with the exception as the error.
CheckFunc = Callable[[], Any]


class ServiceUnavailableError(Exception):
    """A dependency the request needs is unavailable; answer 503, retry later."""

    def __init__(
        self,
        services: str | Sequence[str],
        message: str | None = None,
        retry_after: int = 10,
    ):
        self.services = [services] if isinstance(services, str) else list(services)
        self.retry_after = retry_after
        self.message = message or (
            f"Service temporarily unavailable: {', '.join(self.services)} "
            "cannot be reached. Retry shortly."
        )
        super().__init__(self.message)


def _iso(ts: float | None) -> str | None:
    if ts is None:
        return None
    return datetime.fromtimestamp(ts, tz=UTC).isoformat()


@dataclass
class DependencyState:
    """Last known state of one dependency."""

    name: str
    critical: bool = True
    description: str | None = None
    #: ``None`` until the first probe has finished.
    available: bool | None = None
    #: Wall-clock time of the last change of ``available``.
    since: float | None = None
    last_checked: float | None = None
    last_error: str | None = None
    latency_ms: float | None = None
    consecutive_failures: int = 0
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "available": self.available,
            "status": (
                "unknown"
                if self.available is None
                else "available" if self.available else "unavailable"
            ),
            "critical": self.critical,
            "since": _iso(self.since),
            "last_checked": _iso(self.last_checked),
        }
        if self.description:
            data["description"] = self.description
        if self.latency_ms is not None:
            data["latency_ms"] = self.latency_ms
        if self.last_error and not self.available:
            data["error"] = self.last_error
        if self.consecutive_failures:
            data["consecutive_failures"] = self.consecutive_failures
        if self.details:
            data["details"] = self.details
        return data


@dataclass
class _Dependency:
    check: CheckFunc
    timeout: float
    on_available: Callable[[], Any] | None
    state: DependencyState
    future: Future | None = None
    #: Monotonic time the next probe is due.
    due: float = 0.0


def _interpret(result: Any) -> tuple[bool, str | None, dict[str, Any]]:
    if result is None:
        return True, None, {}
    if isinstance(result, Mapping):
        healthy = bool(result.get("healthy", result.get("available", False)))
        error = result.get("error")
        details = {
            k: v for k, v in result.items() if k not in ("healthy", "available", "error")
        }
        return healthy, (str(error) if error else None), details
    return bool(result), None, {}


DEFAULT_CHECK_INTERVAL = 60.0
DEFAULT_RETRY_INTERVAL = 60.0


def _env_seconds(name: str, default: float) -> float:
    """Read a positive number of seconds from the environment."""
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        logger.warning("Ignoring %s=%r: not a number; using %ss", name, raw, default)
        return default
    return value if value > 0 else default


class DependencyMonitor:
    """Track the availability of the services an application depends on."""

    def __init__(
        self,
        service_name: str = "service",
        *,
        interval: float | None = None,
        retry_interval: float | None = None,
        check_timeout: float = 10.0,
    ):
        """
        Args:
            service_name: Name reported in health payloads and log lines.
            interval: Seconds between probes of an available dependency.
                Defaults to ``DEPENDENCY_CHECK_INTERVAL``, else 60.
            retry_interval: Seconds between probes of an unavailable one.
                Defaults to ``DEPENDENCY_RETRY_INTERVAL``, else 60.
            check_timeout: Default seconds a probe may take before it counts
                as failed.
        """
        self.service_name = service_name
        if interval is None:
            interval = _env_seconds("DEPENDENCY_CHECK_INTERVAL", DEFAULT_CHECK_INTERVAL)
        if retry_interval is None:
            retry_interval = _env_seconds("DEPENDENCY_RETRY_INTERVAL", DEFAULT_RETRY_INTERVAL)
        self.interval = max(0.1, float(interval))
        self.retry_interval = max(0.1, float(retry_interval))
        self.check_timeout = max(0.1, float(check_timeout))
        self._deps: dict[str, _Dependency] = {}
        self._lock = threading.RLock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._executor: ThreadPoolExecutor | None = None
        self._started_at: float | None = None

    # ------------------------------------------------------------------ setup

    def add(
        self,
        name: str,
        check: CheckFunc,
        *,
        critical: bool = True,
        description: str | None = None,
        on_available: Callable[[], Any] | None = None,
        timeout: float | None = None,
    ) -> DependencyMonitor:
        """Register a dependency.

        Args:
            name: Identifier used in health payloads and route requirements.
            check: Probe; see :data:`CheckFunc`.  Runs in a worker thread.
            critical: When down, the service as a whole is ``unavailable``
                (readiness fails).  Non-critical dependencies only make it
                ``degraded``.
            description: Human-readable role, shown in health payloads.
            on_available: Called when the dependency becomes available (also the
                first time).  If it raises, the dependency stays unavailable and
                the hook runs again on the next successful probe.
            timeout: Probe timeout, default ``check_timeout``.
        """
        with self._lock:
            self._deps[name] = _Dependency(
                check=check,
                timeout=float(timeout) if timeout else self.check_timeout,
                on_available=on_available,
                state=DependencyState(name=name, critical=critical, description=description),
            )
        self._wake.set()
        return self

    # -------------------------------------------------------------- lifecycle

    def start(self) -> DependencyMonitor:
        """Start background probing (idempotent).  The first probes run at once."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return self
            self._stop.clear()
            self._started_at = time.time()
            self._executor = ThreadPoolExecutor(
                max_workers=max(2, len(self._deps) + 1),
                thread_name_prefix=f"{self.service_name}-dep-check",
            )
            self._thread = threading.Thread(
                target=self._run, name=f"{self.service_name}-dependency-monitor", daemon=True
            )
            self._thread.start()
        return self

    def stop(self, timeout: float = 5.0) -> None:
        """Stop background probing."""
        self._stop.set()
        self._wake.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout)
        self._thread = None
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _run(self) -> None:
        while not self._stop.is_set():
            self._wake.clear()
            now = time.monotonic()
            with self._lock:
                due = [name for name, dep in self._deps.items() if dep.due <= now]
            if due:
                self._probe(due)
            with self._lock:
                next_due = min((dep.due for dep in self._deps.values()), default=None)
            wait = self.interval if next_due is None else max(0.05, next_due - time.monotonic())
            self._wake.wait(wait)

    # ---------------------------------------------------------------- probing

    def check_now(self, names: Iterable[str] | None = None) -> dict[str, DependencyState]:
        """Probe now (all dependencies, or ``names``) and return their states."""
        with self._lock:
            selected = list(names) if names is not None else list(self._deps)
        self._probe(selected)
        return self.states()

    def _probe(self, names: Sequence[str]) -> None:
        executor = self._executor
        own_executor = executor is None
        if own_executor:
            executor = ThreadPoolExecutor(max_workers=max(1, len(names)))
        try:
            pending: dict[str, tuple[_Dependency, Future, float]] = {}
            for name in names:
                dep = self._deps.get(name)
                if dep is None:
                    continue
                if dep.future is not None and not dep.future.done():
                    # The previous probe is still stuck; do not pile up threads.
                    self._record(dep, False, f"check still running after {dep.timeout:.0f}s", {}, None)
                    continue
                started = time.perf_counter()
                dep.future = executor.submit(self._run_check, dep)
                pending[name] = (dep, dep.future, started)
            for dep, future, started in pending.values():
                try:
                    ok, error, details = future.result(timeout=dep.timeout)
                except FutureTimeoutError:
                    ok, error, details = False, f"check timed out after {dep.timeout:.0f}s", {}
                except Exception as exc:  # noqa: BLE001 - a probe must never crash the monitor
                    ok, error, details = False, f"{type(exc).__name__}: {exc}", {}
                latency = round((time.perf_counter() - started) * 1000, 2)
                self._record(dep, ok, error, details, latency)
        finally:
            if own_executor:
                executor.shutdown(wait=False)

    @staticmethod
    def _run_check(dep: _Dependency) -> tuple[bool, str | None, dict[str, Any]]:
        return _interpret(dep.check())

    def _record(
        self,
        dep: _Dependency,
        ok: bool,
        error: str | None,
        details: dict[str, Any],
        latency_ms: float | None,
    ) -> None:
        state = dep.state
        was = state.available
        if ok and was is not True and dep.on_available is not None:
            try:
                dep.on_available()
            except Exception as exc:
                ok, error = False, f"reachable, but recovery step failed: {type(exc).__name__}: {exc}"
                logger.warning(
                    "[%s] %s is reachable but its recovery step failed: %s",
                    self.service_name,
                    state.name,
                    exc,
                    exc_info=True,
                )
        now = time.time()
        previous_since = state.since
        with self._lock:
            state.last_checked = now
            state.latency_ms = latency_ms
            state.details = details
            if ok:
                state.last_error = None
                state.consecutive_failures = 0
            else:
                state.last_error = error or "check failed"
                state.consecutive_failures += 1
            if was is not ok:
                state.available = ok
                state.since = now
            dep.due = time.monotonic() + (self.interval if ok else self.retry_interval)

        if was is ok:
            if not ok and state.consecutive_failures % 12 == 0:
                logger.warning(
                    "[%s] %s still unavailable after %d checks: %s",
                    self.service_name,
                    state.name,
                    state.consecutive_failures,
                    state.last_error,
                )
            return
        kind = "critical" if state.critical else "optional"
        if ok:
            if was is None:
                logger.info("[%s] %s dependency %s is available", self.service_name, kind, state.name)
            else:
                outage = now - previous_since if previous_since else 0.0
                logger.warning(
                    "[%s] %s dependency %s is available again after %.0fs",
                    self.service_name,
                    kind,
                    state.name,
                    outage,
                )
        else:
            logger.error(
                "[%s] %s dependency %s is unavailable; running in degraded mode until it "
                "recovers (retrying every %.0fs): %s",
                self.service_name,
                kind,
                state.name,
                self.retry_interval,
                state.last_error,
            )

    def report_failure(self, name: str | None = None, error: BaseException | None = None) -> None:
        """Signal that a request just failed to reach ``name`` (``None``: an
        unidentified dependency, so all are re-probed).

        Does not flip the state on its own (one failed request may be a blip):
        it schedules an immediate probe, which decides.
        """
        with self._lock:
            targets = list(self._deps.values()) if name is None else [self._deps.get(name)]
            targets = [dep for dep in targets if dep is not None]
            if not targets:
                return
            for dep in targets:
                dep.due = 0.0
        if error is not None:
            logger.debug(
                "[%s] request failed to reach %s: %s", self.service_name, name or "a dependency", error
            )
        self._wake.set()

    # ------------------------------------------------------------------ state

    @property
    def names(self) -> list[str]:
        with self._lock:
            return list(self._deps)

    def critical_names(self) -> list[str]:
        with self._lock:
            return [n for n, d in self._deps.items() if d.state.critical]

    def states(self) -> dict[str, DependencyState]:
        with self._lock:
            return {
                name: DependencyState(**{**dep.state.__dict__, "details": dict(dep.state.details)})
                for name, dep in self._deps.items()
            }

    def is_available(self, name: str) -> bool:
        """``False`` only when ``name`` is known to be down (unknown counts as up)."""
        with self._lock:
            dep = self._deps.get(name)
            return dep is None or dep.state.available is not False

    def unavailable(self, names: Iterable[str] | None = None) -> list[str]:
        """Names (among ``names``, default all) known to be down."""
        with self._lock:
            selected = list(names) if names is not None else list(self._deps)
            return [
                n for n in selected if n in self._deps and self._deps[n].state.available is False
            ]

    def is_ready(self) -> bool:
        """``True`` unless a critical dependency is known to be down."""
        return not self.unavailable(self.critical_names())

    def require(self, *names: str, retry_after: int | None = None) -> None:
        """Raise :class:`ServiceUnavailableError` if any of ``names`` is down."""
        down = self.unavailable(names)
        if down:
            raise ServiceUnavailableError(
                down, retry_after=retry_after or round(self.retry_interval) or 1
            )

    @property
    def status(self) -> str:
        """``starting``, ``healthy``, ``degraded`` (an optional dependency is down)
        or ``unavailable`` (a critical dependency is down)."""
        with self._lock:
            states = [dep.state for dep in self._deps.values()]
        if any(s.available is False and s.critical for s in states):
            return "unavailable"
        if any(s.available is False for s in states):
            return "degraded"
        if any(s.available is None for s in states):
            return "starting"
        return "healthy"

    def health_report(self) -> dict[str, Any]:
        """JSON-ready summary for health endpoints."""
        status = self.status
        states = self.states()
        return {
            "service": self.service_name,
            "status": status,
            "ready": status != "unavailable",
            "unavailable_services": [n for n, s in states.items() if s.available is False],
            "dependencies": {name: s.to_dict() for name, s in states.items()},
            "checked_at": datetime.now(UTC).isoformat(),
        }


# ---------------------------------------------------------------------------
# Classifying exceptions
# ---------------------------------------------------------------------------

#: (module prefix, class name) pairs of client errors that mean "could not
#: reach the server", matched by name so no client library has to be installed.
_CONNECTIVITY_ERROR_TYPES = {
    ("psycopg2", "OperationalError"),
    ("psycopg2", "InterfaceError"),
    ("psycopg", "OperationalError"),
    ("psycopg", "InterfaceError"),
    ("sqlalchemy", "OperationalError"),
    ("sqlalchemy", "InterfaceError"),
    ("sqlalchemy", "DisconnectionError"),
    ("sqlalchemy", "TimeoutError"),
    ("redis", "ConnectionError"),
    ("redis", "TimeoutError"),
    ("valkey", "ConnectionError"),
    ("valkey", "TimeoutError"),
    ("opensearchpy", "ConnectionError"),
    ("opensearchpy", "ConnectionTimeout"),
    ("elasticsearch", "ConnectionError"),
    ("elasticsearch", "ConnectionTimeout"),
    ("httpx", "ConnectError"),
    ("httpx", "ConnectTimeout"),
    ("httpx", "PoolTimeout"),
    ("requests", "ConnectionError"),
    ("requests", "ConnectTimeout"),
    ("urllib3", "NewConnectionError"),
    ("urllib3", "MaxRetryError"),
}

_CONNECTIVITY_ERRNOS = {
    errno.ECONNREFUSED,
    errno.ECONNRESET,
    errno.ECONNABORTED,
    errno.EHOSTUNREACH,
    errno.ENETUNREACH,
    errno.ETIMEDOUT,
    10060,  # WSAETIMEDOUT
    10061,  # WSAECONNREFUSED
}


def _matches_known_type(exc: BaseException) -> bool:
    for cls in type(exc).__mro__:
        module = cls.__module__ or ""
        for prefix, name in _CONNECTIVITY_ERROR_TYPES:
            if cls.__name__ == name and (module == prefix or module.startswith(prefix + ".")):
                return True
    return False


def is_connectivity_error(
    exc: BaseException, extra_types: Sequence[type] = ()
) -> bool:
    """Whether ``exc`` (or an exception it was raised from) means a dependency
    could not be reached, as opposed to a bug or a bad request.

    Recognises :class:`ServiceUnavailableError`, socket-level connection
    errors and timeouts, and the connection errors of psycopg/psycopg2,
    SQLAlchemy, redis/valkey, opensearch-py, httpx, requests and urllib3.
    """
    seen = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, ServiceUnavailableError):
            return True
        if extra_types and isinstance(current, tuple(extra_types)):
            return True
        if isinstance(current, (ConnectionError, TimeoutError)):
            return True
        if isinstance(current, OSError) and current.errno in _CONNECTIVITY_ERRNOS:
            return True
        if _matches_known_type(current):
            return True
        current = current.__cause__ or current.__context__
    return False


# ---------------------------------------------------------------------------
# FastAPI / Starlette integration
# ---------------------------------------------------------------------------

DEFAULT_EXEMPT_PATHS = ("/health", "/docs", "/redoc", "/openapi.json", "/api/openapi.json")

ResponseFactory = Callable[[list[str], int], Any]


def default_unavailable_response(services: list[str], retry_after: int) -> Any:
    """``503`` JSON body: ``{"detail", "status", "unavailable_services"}``."""
    from starlette.responses import JSONResponse

    return JSONResponse(
        status_code=503,
        content={
            "detail": (
                f"Service temporarily unavailable: {', '.join(services)} cannot be "
                "reached. Retry shortly."
            ),
            "status": "unavailable",
            "unavailable_services": services,
        },
        headers={"Retry-After": str(retry_after)},
    )


class DegradedModeMiddleware:
    """ASGI gate answering 503 for routes whose dependencies are down."""

    def __init__(
        self,
        app: Any,
        monitor: DependencyMonitor,
        route_requirements: Mapping[str, Iterable[str]] | None = None,
        default_requirements: Iterable[str] | None = None,
        exempt_paths: Iterable[str] = DEFAULT_EXEMPT_PATHS,
        response_factory: ResponseFactory | None = None,
        retry_after: int | None = None,
    ):
        self.app = app
        self.monitor = monitor
        # Longest prefix first, so "/v1/jobs" wins over "/v1".
        self.route_requirements = sorted(
            ((p, list(r)) for p, r in (route_requirements or {}).items()),
            key=lambda item: len(item[0]),
            reverse=True,
        )
        self.default_requirements = (
            None if default_requirements is None else list(default_requirements)
        )
        self.exempt_paths = tuple(exempt_paths)
        self.response_factory = response_factory or default_unavailable_response
        self.retry_after = retry_after

    def requirements_for(self, path: str) -> list[str]:
        if any(path == p or path.startswith(p.rstrip("/") + "/") for p in self.exempt_paths):
            return []
        for prefix, required in self.route_requirements:
            if path == prefix or path.startswith(prefix.rstrip("/") + "/"):
                return required
        if self.default_requirements is not None:
            return self.default_requirements
        return self.monitor.critical_names()

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        path = scope.get("path", "")
        root_path = scope.get("root_path", "")
        if root_path and path.startswith(root_path):
            path = path[len(root_path):] or "/"
        if scope.get("method") != "OPTIONS":
            down = self.monitor.unavailable(self.requirements_for(path))
            if down:
                retry_after = self.retry_after or max(1, round(self.monitor.retry_interval))
                response = self.response_factory(down, retry_after)
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)


def install_degraded_mode(
    app: Any,
    monitor: DependencyMonitor,
    *,
    route_requirements: Mapping[str, Iterable[str]] | None = None,
    default_requirements: Iterable[str] | None = None,
    exempt_paths: Iterable[str] = DEFAULT_EXEMPT_PATHS,
    response_factory: ResponseFactory | None = None,
    retry_after: int | None = None,
) -> None:
    """Answer 503 instead of failing while dependencies are down.

    Adds :class:`DegradedModeMiddleware` and an exception handler that turns
    :class:`ServiceUnavailableError` (raised by handlers, e.g. through
    :meth:`DependencyMonitor.require`) into the same 503 response.

    Args:
        app: FastAPI or Starlette application.
        monitor: The service's monitor (start it in the app lifespan).
        route_requirements: Path prefix -> dependency names the route needs.
            The longest matching prefix wins; an empty list means "no gate".
        default_requirements: Dependencies for paths no prefix matches.
            ``None`` (default) means every critical dependency.
        exempt_paths: Never gated (health, docs).  Prefix match.
        response_factory: ``(services, retry_after) -> Response`` to match the
            app's error format; default :func:`default_unavailable_response`.
        retry_after: ``Retry-After`` seconds, default the monitor's retry interval.
    """
    factory = response_factory or default_unavailable_response
    app.add_middleware(
        DegradedModeMiddleware,
        monitor=monitor,
        route_requirements=route_requirements,
        default_requirements=default_requirements,
        exempt_paths=exempt_paths,
        response_factory=factory,
        retry_after=retry_after,
    )

    async def _handler(request: Any, exc: ServiceUnavailableError) -> Any:
        for name in exc.services:
            monitor.report_failure(name, exc)
        return factory(exc.services, exc.retry_after)

    app.add_exception_handler(ServiceUnavailableError, _handler)


def add_dependency_health_routes(
    app: Any,
    monitor: DependencyMonitor,
    *,
    live_path: str | None = "/health",
    ready_path: str | None = "/health/ready",
    extra: Mapping[str, Any] | None = None,
) -> None:
    """Add liveness and readiness routes backed by ``monitor``.

    ``live_path`` always answers 200 (the process is up, so container
    orchestrators must not restart it) with ``status`` ``healthy``,
    ``degraded``, ``unavailable`` or ``starting`` and the per-dependency
    states.  ``ready_path`` answers 503 while a critical dependency is down,
    for load balancers that should stop routing traffic here.  Pass ``None``
    for either path to skip that route (e.g. when the app has its own
    ``/health``).
    """
    from starlette.responses import JSONResponse

    def _payload() -> dict[str, Any]:
        report = monitor.health_report()
        if extra:
            report.update(extra)
        return report

    def _live() -> Any:
        return JSONResponse(_payload())

    def _ready() -> Any:
        report = _payload()
        if report["ready"]:
            return JSONResponse(report)
        retry_after = max(1, round(monitor.retry_interval))
        return JSONResponse(report, status_code=503, headers={"Retry-After": str(retry_after)})

    if hasattr(app, "add_api_route"):  # FastAPI: endpoints take no parameters
        async def live() -> Any:
            return _live()

        async def ready() -> Any:
            return _ready()

        if live_path:
            app.add_api_route(live_path, live, methods=["GET"], include_in_schema=False)
        if ready_path:
            app.add_api_route(ready_path, ready, methods=["GET"], include_in_schema=False)
    else:  # plain Starlette: endpoints take the request
        async def live_request(request: Any) -> Any:
            return _live()

        async def ready_request(request: Any) -> Any:
            return _ready()

        if live_path:
            app.add_route(live_path, live_request, methods=["GET"])
        if ready_path:
            app.add_route(ready_path, ready_request, methods=["GET"])


__all__ = [
    "DEFAULT_EXEMPT_PATHS",
    "DegradedModeMiddleware",
    "DependencyMonitor",
    "DependencyState",
    "ServiceUnavailableError",
    "add_dependency_health_routes",
    "default_unavailable_response",
    "install_degraded_mode",
    "is_connectivity_error",
]
