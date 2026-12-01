from fastapi import HTTPException
from starlette.responses import JSONResponse


class RequestSizeLimit:
    def __init__(self, app, limit=64 * 1024 * 1024):
        self.app = app
        self.limit = limit

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            return await self.app(scope, receive, send)
        for name, value in scope["headers"]:
            if name != b"content-length" or not value.isdigit():
                continue
            digits = value.lstrip(b"0") or b"0"
            if len(digits) > len(str(self.limit)) or int(digits) > self.limit:
                return await JSONResponse({"detail": "Request too large"}, 413)(scope, receive, send)
        received = 0
        async def limited_receive():
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > self.limit:
                raise HTTPException(413, "Request too large")
            return message
        return await self.app(scope, limited_receive, send)
