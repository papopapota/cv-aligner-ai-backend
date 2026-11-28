import logging
import uuid

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from src.infrastructure.adapters.inbound.api.request_id_middleware import (
    RequestIdMiddleware,
)
from src.infrastructure.logging import RequestIdFilter, request_id_var

logger = logging.getLogger("tests.request_id_middleware")


def _build_app() -> FastAPI:
    app = FastAPI()
    app.add_middleware(RequestIdMiddleware)

    @app.get("/")
    async def endpoint() -> dict[str, str]:
        logger.info("primer log")
        logger.info("segundo log")
        return {"status": "ok"}

    return app


async def test_every_log_in_a_request_shares_one_uuid(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.handler.addFilter(RequestIdFilter())
    app = _build_app()

    with caplog.at_level(logging.INFO, logger=logger.name):
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            response = await client.get("/")

    records = [
        record for record in caplog.records if record.name == logger.name
    ]
    assert response.status_code == 200
    assert len(records) == 2
    request_ids = {record.request_id for record in records}
    assert len(request_ids) == 1
    request_id = request_ids.pop()
    assert str(uuid.UUID(request_id)) == request_id
    assert request_id_var.get() != request_id
    assert "x-request-id" not in response.headers
