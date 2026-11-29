from starlette.types import ASGIApp, Receive, Scope, Send

from src.infrastructure.logging import bind_request_id, reset_request_id

_API_PREFIX = "/api/v1"
_HEALTH_PATH = "/health"


def _should_bind_request_id(path: str) -> bool:
    return (
        path == _HEALTH_PATH
        or path == _API_PREFIX
        or path.startswith(f"{_API_PREFIX}/")
    )


class RequestIdMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not _should_bind_request_id(
            scope.get("path", "")
        ):
            await self._app(scope, receive, send)
            return
        token = bind_request_id()
        try:
            await self._app(scope, receive, send)
        finally:
            reset_request_id(token)
