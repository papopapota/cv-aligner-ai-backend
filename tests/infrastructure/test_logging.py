import json
import logging
import uuid
from pathlib import Path

import src.infrastructure.logging as logging_support
from src.infrastructure.logging import (
    ACCESS_LOG_FORMAT,
    DATE_FORMAT,
    LOG_FORMAT,
    PLAIN_LOG_FORMAT,
    RequestIdFilter,
    RequestIdFormatter,
    UTCAccessFormatter,
    UTCFormatter,
    bind_request_id,
    configure_logging,
    request_id_var,
    reset_request_id,
)


def _record(message: str = "mensaje") -> logging.LogRecord:
    return logging.LogRecord(
        "tests.logging",
        logging.INFO,
        __file__,
        1,
        message,
        (),
        None,
    )


def test_request_id_filter_does_not_inject_an_id_outside_a_request() -> None:
    token = request_id_var.set(None)
    record = _record()
    try:
        assert RequestIdFilter().filter(record) is True
        assert not hasattr(record, "request_id")
    finally:
        request_id_var.reset(token)


def test_request_id_filter_injects_a_uuid_when_bound() -> None:
    token = bind_request_id()
    record = _record()
    try:
        assert RequestIdFilter().filter(record) is True
        assert str(uuid.UUID(record.request_id)) == record.request_id
    finally:
        reset_request_id(token)


def test_request_id_filter_preserves_an_explicit_id() -> None:
    token = bind_request_id()
    record = _record()
    record.request_id = "manual"
    try:
        RequestIdFilter().filter(record)
        assert record.request_id == "manual"
    finally:
        reset_request_id(token)


def test_bind_request_id_is_scoped_and_unique() -> None:
    before = request_id_var.get()
    token = bind_request_id()
    during = request_id_var.get()
    try:
        assert before is None
        assert during is not None
        assert str(uuid.UUID(during)) == during
    finally:
        reset_request_id(token)

    assert request_id_var.get() is None


def test_request_id_formatter_uses_the_plain_format_without_an_id() -> None:
    record = _record("hola %s")
    record.msg = "hola %s"
    record.args = ("mundo",)
    record.created = 0.0

    formatted = RequestIdFormatter(LOG_FORMAT, DATE_FORMAT, PLAIN_LOG_FORMAT).format(
        record
    )

    assert formatted == "1970-01-01 00:00:00 UTC INFO tests.logging: hola mundo"


def test_request_id_formatter_uses_the_request_format_when_an_id_exists() -> None:
    record = _record("hola")
    record.created = 0.0
    record.request_id = "id-fijo"

    formatted = RequestIdFormatter(LOG_FORMAT, DATE_FORMAT, PLAIN_LOG_FORMAT).format(
        record
    )

    assert formatted == (
        "1970-01-01 00:00:00 UTC [request_id=id-fijo] "
        "INFO tests.logging: hola"
    )


def test_utc_formatter_still_accepts_an_explicit_request_id() -> None:
    record = _record("hola")
    record.created = 0.0
    record.request_id = "id-fijo"

    formatted = UTCFormatter(LOG_FORMAT, DATE_FORMAT).format(record)

    assert "[request_id=id-fijo]" in formatted


def test_utc_access_formatter_renders_uvicorn_fields_without_an_id() -> None:
    record = logging.LogRecord(
        "uvicorn.access",
        logging.INFO,
        __file__,
        1,
        '%s - "%s %s HTTP/%s" %d',
        ("127.0.0.1:1234", "GET", "/health", "1.1", 200),
        None,
    )
    record.created = 0.0

    formatted = UTCAccessFormatter(
        ACCESS_LOG_FORMAT,
        DATE_FORMAT,
        use_colors=False,
    ).format(record)

    assert formatted == (
        '1970-01-01 00:00:00 UTC INFO uvicorn.access: '
        '127.0.0.1:1234 - "GET /health HTTP/1.1" 200 OK'
    )


def test_configure_logging_uses_a_conditional_formatter() -> None:
    root = logging.getLogger()
    original_handlers = list(root.handlers)
    original_level = root.level
    try:
        root.handlers = []
        configure_logging(level=logging.DEBUG)
        configure_logging(level=logging.DEBUG)

        assert root.level == logging.DEBUG
        assert len(root.handlers) == 1
        handler = root.handlers[0]
        assert isinstance(handler.formatter, RequestIdFormatter)
        assert any(isinstance(item, RequestIdFilter) for item in handler.filters)
    finally:
        root.handlers = original_handlers
        root.setLevel(original_level)


def test_uvicorn_log_config_keeps_system_logs_plain() -> None:
    config_path = (
        Path(__file__).parents[2] / "src" / "infrastructure" / "logging_config.json"
    )

    config = json.loads(config_path.read_text(encoding="utf-8"))

    assert config["version"] == 1
    assert config["filters"]["request_id"]["()"] == (
        "src.infrastructure.logging.RequestIdFilter"
    )
    assert config["formatters"]["default"]["()"] == (
        "src.infrastructure.logging.RequestIdFormatter"
    )
    assert config["formatters"]["default"]["format"] == LOG_FORMAT
    assert config["formatters"]["default"]["plain_format"] == PLAIN_LOG_FORMAT
    assert config["formatters"]["access"]["format"] == logging_support.ACCESS_LOG_FORMAT
    assert config["formatters"]["access"]["()"] == (
        "src.infrastructure.logging.UTCAccessFormatter"
    )
    assert "filters" not in config["handlers"]["access"]
