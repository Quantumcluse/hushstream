"""The chat service: authenticated, TLS 1.3 only, with shaped responses."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import AsyncIterator
from pathlib import Path

import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from . import pki
from .auth import Principal, RateLimiter, TokenStore
from .backend import Backend, BackendError
from .shaper import Profile, Shaper

log = logging.getLogger("hushstream")
REQUEST_SIZE = 4096  # every request body has this exact size, so it cannot reveal the prompt length


async def shaped(backend: Backend, prompt: str, profile: Profile) -> AsyncIterator[bytes]:
    """Run the model and the shaper together, yielding encoded frames."""
    shaper = Shaper(profile)
    if profile.interval_ms:
        async for frame in _fixed_rate(backend, prompt, shaper):
            yield frame
        return
    try:
        async for text in backend.stream(prompt):
            for frame in shaper.push(text.encode()):
                yield frame.encode()
    except BackendError as exc:
        log.warning("model error: %s", exc)
        for frame in shaper.push(b"[the model is unavailable]"):
            yield frame.encode()
    for frame in shaper.finish():
        yield frame.encode()


async def _fixed_rate(backend: Backend, prompt: str, shaper: Shaper) -> AsyncIterator[bytes]:
    async def produce() -> None:
        try:
            async for text in backend.stream(prompt):
                shaper.push(text.encode())
        except BackendError as exc:
            log.warning("model error: %s", exc)
            shaper.push(b"[the model is unavailable]")
        finally:
            shaper.finish()

    loop = asyncio.get_running_loop()
    step, due = shaper.profile.interval_ms / 1000, loop.time()
    producer = asyncio.create_task(produce())
    try:
        while not shaper.closed:
            yield shaper.tick().encode()
            # After a stall the schedule moves on: catching up in a burst would be visible.
            due = max(due + step, loop.time())
            await asyncio.sleep(due - loop.time())
    finally:
        producer.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await producer


def create_app(
    profile: Profile,
    backend: Backend,
    tokens: TokenStore,
    documents: dict | None = None,
    limiter: RateLimiter | None = None,
    max_streams: int = 32,
) -> FastAPI:
    app = FastAPI(title="Hushstream", docs_url=None, redoc_url=None, openapi_url=None)
    limiter = limiter or RateLimiter(per_minute=30, burst=10)
    slots = asyncio.Semaphore(max_streams)

    def caller(request: Request) -> Principal:
        scheme, _, token = request.headers.get("authorization", "").partition(" ")
        principal = tokens.check(token) if scheme.lower() == "bearer" else None
        if principal is None:
            raise HTTPException(401, "invalid token", {"WWW-Authenticate": "Bearer"})
        if not limiter.allow(principal.token_id):
            raise HTTPException(429, "too many requests")
        return principal

    def auditor(principal: Principal = Depends(caller)) -> Principal:  # noqa: B008
        if principal.role != "auditor":
            raise HTTPException(403, "auditor role required")
        return principal

    @app.post("/v1/chat")
    async def chat(request: Request, _: Principal = Depends(caller)):  # noqa: B008
        if request.headers.get("content-length") != str(REQUEST_SIZE):
            raise HTTPException(400, f"requests must be padded to {REQUEST_SIZE} bytes")
        try:
            prompt = json.loads(await request.body())["prompt"]
        except (ValueError, KeyError, TypeError, RecursionError):  # deep nesting recurses
            raise HTTPException(400, "malformed request") from None
        if not isinstance(prompt, str) or not prompt.strip():
            raise HTTPException(400, "empty prompt")
        if slots.locked():
            raise HTTPException(503, "too many open streams")
        await slots.acquire()
        return StreamingResponse(
            _release(shaped(backend, prompt, profile), slots),
            media_type="application/octet-stream",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/v1/policy")
    async def policy(_: Principal = Depends(caller)):  # noqa: B008
        if not documents:
            raise HTTPException(404, "this server runs without a signed policy")
        return JSONResponse(documents["policy"])

    @app.get("/v1/audit")
    async def audit(_: Principal = Depends(auditor)):  # noqa: B008
        if not documents:
            raise HTTPException(404, "this server runs without a signed policy")
        return JSONResponse(documents["audit"])

    @app.get("/healthz")
    async def health():
        return {"status": "ok"}

    return app


async def _release(stream: AsyncIterator[bytes], slots: asyncio.Semaphore) -> AsyncIterator[bytes]:
    try:
        async for item in stream:
            yield item
    finally:
        await stream.aclose()
        slots.release()


def make_server(app: FastAPI, state: Path, host: str = "127.0.0.1", port: int = 0):
    """A uvicorn server that accepts TLS 1.3 only and never logs requests."""
    config = uvicorn.Config(
        app,
        host=host,
        port=port,
        http="h11",
        ws="none",
        lifespan="off",
        access_log=False,
        log_level="warning",
        server_header=False,
        date_header=False,
    )
    config.load()
    config.ssl = pki.server_context(state)
    return uvicorn.Server(config)


@contextlib.asynccontextmanager
async def running(server: uvicorn.Server) -> AsyncIterator[int]:
    """Run a server inside the current event loop and yield its port."""
    server.install_signal_handlers = lambda: None  # older uvicorn versions
    task = asyncio.create_task(server.serve())
    while not server.started:
        if task.done():
            await task
            raise RuntimeError("the server did not start")
        await asyncio.sleep(0.01)
    try:
        yield server.servers[0].sockets[0].getsockname()[1]
    finally:
        server.should_exit = True
        await task
