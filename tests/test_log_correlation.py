import json
import logging
import sys

import pytest

from core_lib.tracing.handlers.otlp_handler import _OTLPWorkerHandler
from core_lib.tracing.logging_context import (
    LoggingContext,
    LoggingContextFilter,
    build_from_metadata,
    request_task_name,
)


def _record(exc_info=None):
    return logging.LogRecord("t", logging.ERROR, __file__, 1, "boom", (), exc_info)


def _attributes(record):
    handler = _OTLPWorkerHandler(
        endpoint="http://unused", headers={}, timeout=1, insecure=False, service_name="t",
        service_version=None, service_instance_id=None, host_name=None, log_channel=None,
    )
    try:
        converted = handler._convert_to_otlp(record)
    finally:
        handler.close()
    return {a["key"]: a["value"] for a in converted["attributes"]}


def test_exception_is_exported():
    try:
        raise ValueError("bad input")
    except ValueError:
        attributes = _attributes(_record(sys.exc_info()))
    assert attributes["exception.type"] == {"stringValue": "ValueError"}
    assert attributes["exception.message"] == {"stringValue": "bad input"}
    assert "Traceback" in attributes["exception.stacktrace"]["stringValue"]


def test_entity_and_job_are_exported():
    record = _record()
    with LoggingContext({"entity_uid": "abc", "job_id": "j1"}):
        LoggingContextFilter().filter(record)
    attributes = _attributes(record)
    assert attributes["entity.uid"] == {"stringValue": "abc"}
    assert attributes["job.id"] == {"stringValue": "j1"}


def test_the_sub_task_is_exported():
    record = _record()
    with LoggingContext({"celery_task_name": "app.tasks.outer"}):
        LoggingContextFilter().filter(record)
        assert _attributes(record)["task.name"] == {"stringValue": "app.tasks.outer"}
        with LoggingContext({"task_name": "crawl"}):
            LoggingContextFilter().filter(record)
    assert _attributes(record)["task.name"] == {"stringValue": "crawl"}


def test_the_sub_task_stays_in_its_service():
    context = {"process_id": "p1", "task_name": "crawl", "celery_task_name": "t", "celery_task_id": "i"}
    with LoggingContext(context):
        sent = json.loads(build_from_metadata(app_name="svc"))
    assert sent["process_id"] == "p1"
    assert not {"task_name", "celery_task_name", "celery_task_id"} & set(sent)


@pytest.mark.parametrize("path, expected", [
    ("/v1/jobs/dd2fa913-a3f8-4a9e-a3cb-d933cdba800c", "GET /v1/jobs/{id}"),
    ("/v1/jobs/3513bbce1b394553b4e14c2e22ed3b83/result", "GET /v1/jobs/{id}/result"),
    ("/v1/docs/doc_997f37f3-3698-4060-9350-d67e6e5b5712", "GET /v1/docs/{id}"),
    ("/faq/documents/151/", "GET /faq/documents/{id}/"),
    ("/v1/answer/questionnaire/async", "GET /v1/answer/questionnaire/async"),
])
def test_request_names_collapse_record_ids(path, expected):
    assert request_task_name("GET", path) == expected
