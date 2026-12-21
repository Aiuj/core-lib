# Degraded Mode - Quick Reference

A service that cannot reach a dependency (database, search engine, queue,
downstream API) should still start, say which dependency is missing, and
answer requests that need it with a retryable `503`. It should recover on its
own when the dependency comes back. `core_lib.api_utils` provides the pieces.

| Piece | Role |
|---|---|
| `DependencyMonitor` | Probes dependencies in a background thread, every `retry_interval` while down and every `interval` while up (both 60s by default; override with `DEPENDENCY_RETRY_INTERVAL` / `DEPENDENCY_CHECK_INTERVAL`, in seconds). Logs each outage and recovery. |
| `install_degraded_mode(app, monitor, ...)` | ASGI gate that answers `503` + `Retry-After` for routes whose dependencies are down, plus a handler for `ServiceUnavailableError`. |
| `add_dependency_health_routes(app, monitor)` | `/health` (always 200, reports each dependency) and `/health/ready` (503 while a critical dependency is down). |
| `JobWorker(ready_check=monitor.is_ready)` | The worker takes no new jobs while not ready, so jobs stay queued instead of failing. |
| `is_connectivity_error(exc)` | Tells "could not reach the server" from other errors (psycopg/SQLAlchemy, redis/valkey, opensearch-py, httpx, requests, sockets), following `__cause__`/`__context__`. |

## Usage

```python
from contextlib import asynccontextmanager
from core_lib.api_utils import (
    DependencyMonitor, install_degraded_mode, add_dependency_health_routes,
)

monitor = DependencyMonitor("my-service")
monitor.add("postgres", check_postgres)                    # critical
monitor.add("job_queue", check_queue, critical=False)      # optional
monitor.add("db_schema", check_db, on_available=create_schema)  # hook on (re)connect

@asynccontextmanager
async def lifespan(app):
    monitor.start()          # idempotent; mounted sub-apps' lifespans do not run
    yield
    monitor.stop()

app = FastAPI(lifespan=lifespan)
install_degraded_mode(
    app, monitor,
    route_requirements={"/v1/jobs": ["job_queue"], "/v1/excel": []},
    default_requirements=None,   # None: unmatched paths need every critical dependency
)
add_dependency_health_routes(app, monitor)
```

A check returns `True`/`False`, `None` (healthy), or a dict with `healthy` (and
optionally `error` and details). If it raises, the check failed. It has a
timeout (`check_timeout`, 10s by default).

## Semantics

- **Critical vs optional.** A critical dependency that is down makes the status
  `unavailable`, and `/health/ready` answers 503. An optional one that is down
  makes it `degraded`. Route gating uses `route_requirements` either way.
- **Unknown counts as available.** Until the first probe finishes, nothing is
  gated and the status is `starting`.
- **`/health` stays 200.** Container healthchecks (`curl -f /health`) must not
  restart a degraded service. Use `/health/ready` for load balancers.
- **`report_failure(name=None)`** asks for an immediate re-probe after a
  request hit a connection error. It does not flip the state by itself.
- **`on_available`** runs on every transition to available, including the
  first one. If it raises, the dependency stays unavailable and the hook runs
  again on the next probe. Use it for idempotent recovery steps such as
  creating a schema.
- **Response format.** Pass `response_factory(services, retry_after)` to match
  the app's error envelope.
- **Auth.** Call `install_degraded_mode` before `configure_app_auth`, so that
  authentication still runs first.

See also: [Health Check](./HEALTH_CHECK_QUICK_REFERENCE.md), [Job Queue](./JOB_QUEUE_QUICK_REFERENCE.md).
