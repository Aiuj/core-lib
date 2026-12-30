import logging
import sys

from core_lib.tracing.handlers.otlp_handler import _OTLPWorkerHandler
from core_lib.tracing.logging_context import LoggingContext, LoggingContextFilter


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
