import json
import logging
import uuid
from pathlib import Path

import src.infrastructure.logging as logging_support
from src.infrastructure.logging import (
    ACCESS_LOG_FORMAT,
    DATE_FORMAT,
    LOG_FORMAT,
    RequestIdFilter,
    UTCAccessFormatter,
    UTCFormatter,
    bind_request_id,
    configure_logging,
    request_id_var,
    reset_request_id,
)


def test_request_id_filter_injects_a_uuid_when_missing() -> None:
    record = logging.LogRecord(
        "tests.logging",
        logging.INFO,
        __file__,
        1,
        "mensaje",
        (),
        None,
    )

    assert RequestIdFilter().filter(record) is True
    assert str(uuid.UUID(record.request_id)) == record.request_id


def test_request_id_filter_preserves_an_explicit_id() -> None:
    record = logging.LogRecord(
        "tests.logging",
        logging.INFO,
        __file__,
        1,
        "mensaje",
        (),
        None,
    )
    record.request_id = "manual"

    RequestIdFilter().filter(record)

    assert record.request_id == "manual"


def test_bind_request_id_is_scoped_and_unique() -> None:
    before = request_id_var.get()
    token = bind_request_id()
    during = request_id_var.get()
    try:
        assert during != before
        assert str(uuid.UUID(during)) == during
    finally:
        reset_request_id(token)

    assert request_id_var.get() == before


def test_utc_formatter_renders_date_time_seconds_and_request_id() -> None:
    record = logging.LogRecord(
        "tests.logging",
        logging.INFO,
        __file__,
        1,
        "hola %s",
        ("mundo",),
        None,
    )
    record.created = 0.0
    record.request_id = "id-fijo"

    formatted = UTCFormatter(LOG_FORMAT, DATE_FORMAT).format(record)

    assert formatted == (
        "1970-01-01 00:00:00 UTC [request_id=id-fijo] "
        "INFO tests.logging: hola mundo"
    )


def test_utc_access_formatter_renders_uvicorn_fields() -> None:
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
    record.request_id = "id-fijo"

    formatted = UTCAccessFormatter(
        ACCESS_LOG_FORMAT,
        DATE_FORMAT,
        use_colors=False,
    ).format(record)

    assert formatted == (
        "1970-01-01 00:00:00 UTC [request_id=id-fijo] INFO uvicorn.access: "
        '127.0.0.1:1234 - "GET /health HTTP/1.1" 200 OK'
    )


def test_configure_logging_adds_one_filtered_handler() -> None:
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
        assert isinstance(handler.formatter, UTCFormatter)
        assert any(isinstance(item, RequestIdFilter) for item in handler.filters)
    finally:
        root.handlers = original_handlers
        root.setLevel(original_level)


def test_uvicorn_log_config_is_valid_and_uses_the_request_id_filter() -> None:
    config_path = (
        Path(__file__).parents[2] / "src" / "infrastructure" / "logging_config.json"
    )

    config = json.loads(config_path.read_text(encoding="utf-8"))

    assert config["version"] == 1
    assert config["filters"]["request_id"]["()"] == (
        "src.infrastructure.logging.RequestIdFilter"
    )
    assert config["formatters"]["default"]["format"] == logging_support.LOG_FORMAT
    assert config["formatters"]["access"]["format"] == logging_support.ACCESS_LOG_FORMAT
    assert config["formatters"]["access"]["()"] == (
        "src.infrastructure.logging.UTCAccessFormatter"
    )
