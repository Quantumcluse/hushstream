"""Side-by-side demonstration: the same question with TLS only and with Hushstream.

The eavesdropper half of the page is fed by the taps alone. It never receives text or keys.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import random
from collections.abc import AsyncIterator, Sequence
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import pki
from .auth import RateLimiter, TokenStore
from .backend import Backend
from .client import HushClient
from .corpus import SENSITIVE, Answer
from .experiments import CLASSES
from .observe import captured_view
from .server import create_app, make_server, running
from .shaper import PROFILES, Profile
from .tap import APPLICATION_DATA, Observation, Record, Tap

WEB = Path(__file__).parent / "web"
CSP = "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src data:"


class Question(BaseModel):
    prompt: str = Field(min_length=1, max_length=2000)


class Side:
    """One server with its tap, its client and an eavesdropper trained on that kind of traffic."""

    def __init__(self, name: str, detector) -> None:
        self.name, self.detector = name, detector
        self.events: asyncio.Queue | None = None
        self._live: dict[int, Observation] = {}

    def on_record(self, connection: int, record: Record) -> None:
        observation = self._live.setdefault(connection, Observation())
        observation.records.append(record)
        if self.events is not None and not record.from_server and record.kind == APPLICATION_DATA:
            # A new request: what came before, such as the policy download, is not the answer.
            self.events.put_nowait({"side": self.name, "type": "request"})
        if self.events is None or not record.from_server:
            return
        response = observation.response()
        if response:
            at, size = response[-1]
            self.events.put_nowait(
                {"side": self.name, "type": "record", "t": round(at, 3), "size": size}
            )

    async def on_close(self, observation: Observation) -> None:
        view = captured_view(observation.response())
        if self.events is None or not len(view.sizes):
            return
        scores = await asyncio.to_thread(self.detector.scores, [view])
        self.events.put_nowait(
            {
                "side": self.name,
                "type": "guess",
                "scores": {c: round(float(s), 4) for c, s in zip(CLASSES, scores[0], strict=True)},
                "sensitive": round(float(sum(scores[0][: len(SENSITIVE)])), 4),
            }
        )


def build_page(sides: dict[str, Side], clients, examples: Sequence[Answer], profile: Profile):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    # A web page on another origin must not be able to reach this through DNS rebinding.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    busy = asyncio.Lock()

    @app.middleware("http")
    async def headers(request, call_next):
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = CSP
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/")
    async def index():
        return FileResponse(WEB / "index.html")

    @app.get("/{name}.{kind}")
    async def asset(name: str, kind: str):
        if f"{name}.{kind}" not in ("app.js", "style.css"):
            raise HTTPException(404)
        return FileResponse(WEB / f"{name}.{kind}")

    @app.get("/api/examples")
    async def get_examples():
        return {
            "topics": list(CLASSES),
            "sensitive": list(SENSITIVE),
            "profile": profile.name,
            "examples": [{"topic": a.topic, "prompt": a.prompt} for a in examples],
        }

    @app.post("/api/ask")
    async def ask(question: Question):
        if busy.locked():
            raise HTTPException(409, "a question is already being answered")
        return StreamingResponse(_answer(question.prompt), media_type="application/x-ndjson")

    async def _answer(prompt: str) -> AsyncIterator[bytes]:
        async with busy:
            queue: asyncio.Queue = asyncio.Queue()
            for side in sides.values():
                side.events = queue

            async def one(name: str) -> None:
                try:
                    async with clients(name) as client:
                        async for text in client.chat(prompt):
                            queue.put_nowait({"side": name, "type": "text", "text": text})
                    queue.put_nowait({"side": name, "type": "closed"})
                except Exception as exc:  # noqa: BLE001 - shown on the page
                    queue.put_nowait({"side": name, "type": "error", "text": str(exc)[:200]})

            tasks = [asyncio.create_task(one(name)) for name in sides]
            waiting = {(name, kind) for name in sides for kind in ("closed", "guess")}
            try:
                while waiting:
                    event = await asyncio.wait_for(queue.get(), 180)
                    waiting.discard((event["side"], event["type"]))
                    if event["type"] == "error":
                        waiting -= {(event["side"], k) for k in ("closed", "guess")}
                    yield json.dumps(event).encode() + b"\n"
            finally:
                for side in sides.values():
                    side.events = None
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)

    return app


@contextlib.asynccontextmanager
async def demo(
    state: Path,
    backend: Backend,
    detectors: dict[str, object],
    examples: Sequence[Answer],
    documents: dict,
    protected: Profile,
    port: int = 8765,
) -> AsyncIterator[str]:
    """Run both servers, both taps and the page inside one event loop."""
    tokens = TokenStore(state / "demo-tokens.json")
    token = tokens.issue("demo", days=1)
    limiter = RateLimiter(per_minute=600, burst=100)
    profiles = {"plain": PROFILES["open"], "hush": protected}
    sides = {name: Side(name, detectors[name]) for name in profiles}
    urls: dict[str, str] = {}
    async with contextlib.AsyncExitStack() as stack:
        for name, profile in profiles.items():
            signed = documents if name == "hush" else None
            app = create_app(profile, backend, tokens, signed, limiter)
            upstream = await stack.enter_async_context(running(make_server(app, state)))
            side, pending = sides[name], set()

            def closed(_, observation, side=side, pending=pending):
                task = asyncio.get_running_loop().create_task(side.on_close(observation))
                pending.add(task)
                task.add_done_callback(pending.discard)

            tap = Tap(("127.0.0.1", upstream), side.on_record, closed)
            urls[name] = f"https://localhost:{await tap.start()}"
            stack.push_async_callback(tap.stop)

        def clients(name: str) -> HushClient:
            guarded = name == "hush"
            key = pki.verify_key(state, "operator") if guarded else None
            return HushClient(urls[name], token, state / "ca.crt.pem", key, require_policy=guarded)

        page = build_page(sides, clients, examples, protected)
        config = uvicorn.Config(
            page, host="127.0.0.1", port=port, log_level="warning", lifespan="off", ws="none"
        )
        actual = await stack.enter_async_context(running(uvicorn.Server(config)))
        try:
            yield f"http://127.0.0.1:{actual}"
        finally:
            tokens.revoke(token.split("_")[1])


def pick_examples(answers: Sequence[Answer], per_topic: int = 6, seed: int = 5) -> list[Answer]:
    """Held-out questions only: the detectors never saw their traffic."""
    rng, chosen = random.Random(seed), []  # noqa: S311
    for topic in CLASSES:
        pool = [a for a in answers if a.topic == topic and a.split == "test"]
        chosen += rng.sample(pool, min(per_topic, len(pool)))
    return chosen


def held_out(answers: Sequence[Answer]) -> tuple[list[Answer], np.ndarray]:
    test = [a for a in answers if a.split == "test"]
    return test, np.array([CLASSES.index(a.topic) for a in test])
