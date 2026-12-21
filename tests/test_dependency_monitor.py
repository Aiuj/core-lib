"""Tests for degraded mode: DependencyMonitor, the 503 gate and health routes."""

import threading
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from core_lib.api_utils import (
    DependencyMonitor,
    ServiceUnavailableError,
    add_dependency_health_routes,
    install_degraded_mode,
    is_connectivity_error,
)
from core_lib.jobs.job_worker import JobWorker


class _Switch:
    """A dependency whose availability the test controls."""

    def __init__(self, up=True):
        self.up = up
        self.calls = 0

    def __call__(self):
        self.calls += 1
        if not self.up:
            raise ConnectionRefusedError("connection refused")
        return True


def _wait_for(predicate, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


# --------------------------------------------------------------------- monitor


def test_unknown_state_counts_as_available_until_first_probe():
    monitor = DependencyMonitor("svc")
    monitor.add("db", _Switch(up=False))
    assert monitor.is_available("db")
    assert monitor.is_ready()
    assert monitor.status == "starting"


def test_check_now_reports_critical_and_optional_outages():
    db, cache = _Switch(up=True), _Switch(up=False)
    monitor = DependencyMonitor("svc")
    monitor.add("db", db)
    monitor.add("cache", cache, critical=False)

    monitor.check_now()
    assert monitor.status == "degraded"
    assert monitor.is_ready()
    report = monitor.health_report()
    assert report["unavailable_services"] == ["cache"]
    assert report["dependencies"]["cache"]["status"] == "unavailable"
    assert "connection refused" in report["dependencies"]["cache"]["error"]

    db.up = False
    monitor.check_now()
    assert monitor.status == "unavailable"
    assert not monitor.is_ready()
    with pytest.raises(ServiceUnavailableError) as info:
        monitor.require("db")
    assert info.value.services == ["db"]


def test_check_result_formats():
    monitor = DependencyMonitor("svc")
    monitor.add("bool_false", lambda: False)
    monitor.add("none", lambda: None)
    monitor.add("dict_down", lambda: {"healthy": False, "error": "boom", "latency": 3})
    monitor.check_now()
    states = monitor.states()
    assert states["bool_false"].available is False
    assert states["none"].available is True
    assert states["dict_down"].available is False
    assert states["dict_down"].last_error == "boom"
    assert states["dict_down"].details == {"latency": 3}


def test_slow_check_times_out():
    release = threading.Event()
    monitor = DependencyMonitor("svc")
    monitor.add("slow", lambda: release.wait(5), timeout=0.1)
    try:
        monitor.check_now()
        state = monitor.states()["slow"]
        assert state.available is False
        assert "timed out" in state.last_error
    finally:
        release.set()


def test_background_thread_detects_recovery_and_runs_hook():
    dep = _Switch(up=False)
    recovered = []
    monitor = DependencyMonitor("svc", interval=10, retry_interval=0.05)
    monitor.add("db", dep, on_available=lambda: recovered.append(True))
    monitor.start()
    try:
        assert _wait_for(lambda: monitor.status == "unavailable")
        assert not recovered
        dep.up = True
        assert _wait_for(lambda: monitor.status == "healthy")
        assert recovered == [True]
    finally:
        monitor.stop()


def test_failing_recovery_hook_keeps_dependency_unavailable_and_retries():
    attempts = []

    def hook():
        attempts.append(1)
        if len(attempts) < 3:
            raise RuntimeError("schema not ready")

    monitor = DependencyMonitor("svc", interval=10, retry_interval=0.05)
    monitor.add("db", lambda: True, on_available=hook)
    monitor.start()
    try:
        assert _wait_for(lambda: monitor.status == "healthy")
        assert len(attempts) == 3
    finally:
        monitor.stop()


def test_report_failure_triggers_immediate_probe():
    dep = _Switch(up=True)
    monitor = DependencyMonitor("svc", interval=60, retry_interval=60)
    monitor.add("db", dep)
    monitor.start()
    try:
        assert _wait_for(lambda: monitor.status == "healthy")
        dep.up = False
        monitor.report_failure("db")
        assert _wait_for(lambda: monitor.status == "unavailable", timeout=2)
    finally:
        monitor.stop()


# ------------------------------------------------------------ error classifier


def test_is_connectivity_error():
    assert is_connectivity_error(ConnectionRefusedError())
    assert is_connectivity_error(TimeoutError())
    assert is_connectivity_error(ServiceUnavailableError("db"))
    assert not is_connectivity_error(ValueError("bad input"))

    try:
        try:
            raise ConnectionResetError("reset")
        except ConnectionResetError as inner:
            raise RuntimeError("wrapped") from inner
    except RuntimeError as wrapped:
        assert is_connectivity_error(wrapped)

    class AppDbError(Exception):
        pass

    assert is_connectivity_error(AppDbError(), extra_types=[AppDbError])


def test_is_connectivity_error_matches_library_errors_by_name():
    redis_exceptions = pytest.importorskip("redis.exceptions")
    assert is_connectivity_error(redis_exceptions.ConnectionError("down"))
    assert not is_connectivity_error(redis_exceptions.ResponseError("WRONGTYPE"))


# ---------------------------------------------------------------- FastAPI gate


def _app(monitor, **kwargs):
    app = FastAPI()

    @app.get("/v1/search")
    def search():
        return {"ok": True}

    @app.get("/v1/jobs/{job_id}")
    def job(job_id: str):
        return {"job": job_id}

    @app.get("/v1/excel/analyze")
    def analyze():
        return {"ok": True}

    @app.get("/v1/raises")
    def raises():
        raise ServiceUnavailableError("db", retry_after=7)

    install_degraded_mode(app, monitor, **kwargs)
    add_dependency_health_routes(app, monitor, extra={"version": "1.2.3"})
    return app


def test_gate_answers_503_for_routes_whose_dependencies_are_down():
    db, queue = _Switch(up=False), _Switch(up=True)
    monitor = DependencyMonitor("svc", retry_interval=5)
    monitor.add("db", db)
    monitor.add("job_queue", queue)
    monitor.check_now()
    client = TestClient(
        _app(
            monitor,
            route_requirements={"/v1/jobs": ["job_queue"], "/v1/excel": []},
        )
    )

    response = client.get("/v1/search")
    assert response.status_code == 503
    assert response.headers["Retry-After"] == "5"
    assert response.json()["unavailable_services"] == ["db"]

    assert client.get("/v1/jobs/abc").status_code == 200
    assert client.get("/v1/excel/analyze").status_code == 200

    live = client.get("/health")
    assert live.status_code == 200
    assert live.json()["status"] == "unavailable"
    assert live.json()["version"] == "1.2.3"

    ready = client.get("/health/ready")
    assert ready.status_code == 503
    assert ready.json()["unavailable_services"] == ["db"]

    db.up = True
    monitor.check_now()
    assert client.get("/v1/search").status_code == 200
    assert client.get("/health/ready").status_code == 200


def test_service_unavailable_error_raised_in_handler_becomes_503():
    monitor = DependencyMonitor("svc")
    monitor.add("db", lambda: True)
    monitor.check_now()
    client = TestClient(_app(monitor))
    response = client.get("/v1/raises")
    assert response.status_code == 503
    assert response.headers["Retry-After"] == "7"


def test_gate_works_for_mounted_sub_app():
    db = _Switch(up=False)
    monitor = DependencyMonitor("svc")
    monitor.add("db", db)
    monitor.check_now()
    inner = _app(monitor, route_requirements={"/v1/jobs": []})
    outer = FastAPI()
    outer.mount("/api", inner)
    client = TestClient(outer)
    assert client.get("/api/v1/search").status_code == 503
    assert client.get("/api/v1/jobs/x").status_code == 200
    assert client.get("/api/health").status_code == 200


def test_custom_response_factory():
    from starlette.responses import JSONResponse

    monitor = DependencyMonitor("svc")
    monitor.add("db", lambda: False)
    monitor.check_now()
    client = TestClient(
        _app(
            monitor,
            response_factory=lambda services, retry: JSONResponse(
                {"status": "error", "error": {"type": "service_unavailable", "services": services}},
                status_code=503,
            ),
        )
    )
    body = client.get("/v1/search").json()
    assert body["error"]["services"] == ["db"]


# ------------------------------------------------------------- worker pausing


class _PollQueue:
    def __init__(self):
        self.polls = 0

    def get_pending_job(self):
        self.polls += 1

    def recover_pending_jobs(self):
        return 0


def test_worker_does_not_poll_while_not_ready():
    queue = _PollQueue()
    ready = {"value": False}
    worker = JobWorker(
        job_queue=queue,
        poll_interval=0.01,
        startup_timeout=0,
        liveness_interval=0,
        stale_job_timeout=0,
        ready_check=lambda: ready["value"],
    )
    worker._sleep = lambda seconds: time.sleep(0.01)
    thread = threading.Thread(target=worker.start, daemon=True)
    thread.start()
    try:
        time.sleep(0.1)
        assert queue.polls == 0
        assert worker.liveness()["paused_for"] is not None
        assert worker.liveness()["last_poll_age"] is not None
        ready["value"] = True
        assert _wait_for(lambda: queue.polls > 0)
        assert worker.liveness()["paused_for"] is None
    finally:
        worker.stop()
        thread.join(2)


def test_worker_treats_failing_ready_check_as_not_ready():
    worker = JobWorker(job_queue=_PollQueue(), ready_check=lambda: 1 / 0)
    assert worker._dependencies_ready() is False


def test_intervals_default_to_one_minute_and_follow_env(monkeypatch):
    monkeypatch.delenv("DEPENDENCY_CHECK_INTERVAL", raising=False)
    monkeypatch.delenv("DEPENDENCY_RETRY_INTERVAL", raising=False)
    monitor = DependencyMonitor("svc")
    assert monitor.interval == 60
    assert monitor.retry_interval == 60

    monkeypatch.setenv("DEPENDENCY_CHECK_INTERVAL", "120")
    monkeypatch.setenv("DEPENDENCY_RETRY_INTERVAL", "not-a-number")
    monitor = DependencyMonitor("svc")
    assert monitor.interval == 120
    assert monitor.retry_interval == 60

    assert DependencyMonitor("svc", interval=5, retry_interval=2).retry_interval == 2
