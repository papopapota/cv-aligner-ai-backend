import logging
import time
import uuid
from contextvars import ContextVar, Token
from typing import Any

from uvicorn.logging import AccessFormatter

LOG_FORMAT = (
    "%(asctime)s UTC [request_id=%(request_id)s] "
    "%(levelname)s %(name)s: %(message)s"
)
ACCESS_LOG_FORMAT = (
    "%(asctime)s UTC [request_id=%(request_id)s] "
    '%(levelname)s %(name)s: %(client_addr)s - "%(request_line)s" %(status_code)s'
)
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

request_id_var: ContextVar[str] = ContextVar(
    "request_id",
    default=str(uuid.uuid4()),
)
_original_record_factory = logging.getLogRecordFactory()


def bind_request_id() -> Token[str]:
    return request_id_var.set(str(uuid.uuid4()))


def reset_request_id(token: Token[str]) -> None:
    request_id_var.reset(token)


def request_id_record_factory(*args: Any, **kwargs: Any) -> logging.LogRecord:
    record = _original_record_factory(*args, **kwargs)
    record.request_id = request_id_var.get()
    return record


class RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "request_id"):
            record.request_id = request_id_var.get()
        return True


class UTCFormatter(logging.Formatter):
    def formatTime(
        self,
        record: logging.LogRecord,
        datefmt: str | None = None,
    ) -> str:
        pattern = datefmt or self.default_time_format
        return time.strftime(pattern, time.gmtime(record.created))


class UTCAccessFormatter(AccessFormatter):
    def formatTime(
        self,
        record: logging.LogRecord,
        datefmt: str | None = None,
    ) -> str:
        pattern = datefmt or self.default_time_format
        return time.strftime(pattern, time.gmtime(record.created))


def configure_logging(level: int = logging.INFO) -> None:
    logging.setLogRecordFactory(request_id_record_factory)
    root = logging.getLogger()
    root.setLevel(level)
    if not root.handlers:
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(UTCFormatter(LOG_FORMAT, DATE_FORMAT))
        stream_handler.addFilter(RequestIdFilter())
        root.addHandler(stream_handler)
        return
    for existing_handler in root.handlers:
        if not any(
            isinstance(item, RequestIdFilter) for item in existing_handler.filters
        ):
            existing_handler.addFilter(RequestIdFilter())
