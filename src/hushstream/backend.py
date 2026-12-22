"""Where answers come from: a local llama.cpp server, or a replay of recorded answers."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Iterable
from typing import Protocol

import httpx

from .corpus import SYSTEM_PROMPT, Answer


class BackendError(RuntimeError):
    """The language model could not answer."""


class Backend(Protocol):
    def stream(self, prompt: str) -> AsyncIterator[str]: ...


class LlamaBackend:
    """Streams from llama-server, which must listen on this machine only."""

    def __init__(self, url: str, max_tokens: int = 160, temperature: float = 0.7) -> None:
        self.max_tokens, self.temperature = max_tokens, temperature
        self._client = httpx.AsyncClient(base_url=url, timeout=httpx.Timeout(300, connect=5))

    async def events(self, prompt: str, seed: int | None = None) -> AsyncIterator[tuple[str, str]]:
        """Yield (text, stop reason) per token; the reason is empty until the last event."""
        body = {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "stream": True,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }
        if seed is not None:
            body["seed"] = seed
        try:
            async with self._client.stream("POST", "/v1/chat/completions", json=body) as response:
                if response.status_code != 200:
                    raise BackendError(f"model server answered {response.status_code}")
                async for line in response.aiter_lines():
                    if not line.startswith("data: ") or line == "data: [DONE]":
                        continue
                    for choice in json.loads(line[6:]).get("choices", []):
                        text = choice["delta"].get("content") or ""
                        yield text, choice.get("finish_reason") or ""
        except httpx.HTTPError as exc:
            raise BackendError("model server is not reachable") from exc

    async def stream(self, prompt: str) -> AsyncIterator[str]:
        async for text, _ in self.events(prompt):
            if text:
                yield text

    async def close(self) -> None:
        await self._client.aclose()


class ReplayBackend:
    """Replays recorded answers with their original token timing."""

    def __init__(self, answers: Iterable[Answer], speed: float = 1.0) -> None:
        self._answers = {a.prompt: a for a in answers}
        self.speed = speed

    async def stream(self, prompt: str) -> AsyncIterator[str]:
        answer = self._answers.get(prompt)
        if answer is None:
            raise BackendError("this prompt has no recorded answer")
        loop = asyncio.get_running_loop()
        start = loop.time()
        for chunk, at in zip(answer.chunks, answer.times, strict=True):
            await asyncio.sleep(max(0.0, start + at / self.speed - loop.time()))
            yield chunk
        await asyncio.sleep(max(0.0, start + answer.end / self.speed - loop.time()))
