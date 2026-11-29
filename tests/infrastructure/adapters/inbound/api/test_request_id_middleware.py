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
    app = FastAPI(docs_url=None, openapi_url=None)
    app.add_middleware(RequestIdMiddleware)

    @app.get("/")
    @app.get("/health")
    @app.get("/api/v1")
    @app.get("/api/v1/cvs")
    @app.get("/otra-ruta")
    @app.get("/docs")
    @app.get("/openapi.json")
    async def endpoint() -> dict[str, str]:
        logger.info("primer log")
        logger.info("segundo log")
        return {"status": "ok"}

    return app


def _records(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [record for record in caplog.records if record.name == logger.name]


@pytest.mark.parametrize("path", ["/health", "/api/v1", "/api/v1/cvs"])
async def test_exposed_endpoints_share_one_uuid(
    caplog: pytest.LogCaptureFixture,
    path: str,
) -> None:
    caplog.handler.addFilter(RequestIdFilter())
    app = _build_app()

    with caplog.at_level(logging.INFO, logger=logger.name):
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            response = await client.get(path)

    records = _records(caplog)
    assert response.status_code == 200
    assert len(records) == 2
    request_ids = {getattr(record, "request_id", None) for record in records}
    assert len(request_ids) == 1
    request_id = request_ids.pop()
    assert request_id is not None
    assert str(uuid.UUID(request_id)) == request_id
    assert request_id_var.get() is None


@pytest.mark.parametrize("path", ["/", "/docs", "/openapi.json", "/otra-ruta"])
async def test_other_routes_have_no_request_id(
    caplog: pytest.LogCaptureFixture,
    path: str,
) -> None:
    caplog.handler.addFilter(RequestIdFilter())
    app = _build_app()

    with caplog.at_level(logging.INFO, logger=logger.name):
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            response = await client.get(path)

    records = _records(caplog)
    assert response.status_code == 200
    assert len(records) == 2
    assert all(not hasattr(record, "request_id") for record in records)
    assert request_id_var.get() is None


async def test_no_request_id_is_returned_in_the_response_headers() -> None:
    app = _build_app()

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        response = await client.get("/api/v1/cvs")

    assert "x-request-id" not in response.headers
