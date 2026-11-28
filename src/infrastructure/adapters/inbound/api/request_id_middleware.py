from starlette.types import ASGIApp, Receive, Scope, Send

from src.infrastructure.logging import bind_request_id, reset_request_id


class RequestIdMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        token = bind_request_id()
        try:
            await self._app(scope, receive, send)
        finally:
            reset_request_id(token)
