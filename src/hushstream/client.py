"""A client that checks the server, the policy and the shape of the traffic it receives."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from pathlib import Path

import httpx

from . import pki, policy
from .framing import DONE, FrameDecoder
from .server import REQUEST_SIZE
from .shaper import Profile


class ConformanceError(RuntimeError):
    """The server does not shape traffic the way its signed policy promises."""


def pad_request(prompt: str) -> bytes:
    """JSON body of exactly REQUEST_SIZE bytes."""
    empty = json.dumps({"prompt": prompt, "pad": ""}).encode()
    missing = REQUEST_SIZE - len(empty)
    if missing < 0:
        raise ValueError(f"the prompt is too long by {-missing} bytes")
    return json.dumps({"prompt": prompt, "pad": "x" * missing}).encode()


def check_shape(profile: Profile, sizes: list[int]) -> None:
    """Raise if the frame sizes break the promise made by ``profile``."""
    if profile.frame_size and any(s != profile.frame_size for s in sizes):
        raise ConformanceError("a frame has the wrong size")
    if profile.bucket and any(s % profile.bucket for s in sizes):
        raise ConformanceError("a frame is not padded to its bucket")
    if profile.length_step and len(sizes) % profile.length_step:
        raise ConformanceError("the number of frames reveals the answer length")


class HushClient:
    """``require_policy=False`` is only for measuring unprotected baselines."""

    def __init__(
        self,
        url: str,
        token: str,
        ca_file: Path,
        operator_key=None,
        *,
        require_policy: bool = True,
    ) -> None:
        if require_policy and operator_key is None:
            raise ValueError("the operator's public key is needed to check the policy")
        self.require_policy, self.operator_key = require_policy, operator_key
        self.profile: Profile | None = None
        self._http = httpx.AsyncClient(
            base_url=url,
            verify=pki.client_context(ca_file),
            headers={"Authorization": f"Bearer {token}", "Accept-Encoding": "identity"},
            timeout=httpx.Timeout(120, connect=5),
            trust_env=False,
        )

    async def __aenter__(self) -> HushClient:
        return self

    async def __aexit__(self, *_) -> None:
        await self._http.aclose()

    async def _load_policy(self) -> None:
        response = await self._http.get("/v1/policy")
        response.raise_for_status()
        body = policy.verify("policy", response.json(), self.operator_key)
        if time.time() >= body["expires"]:
            raise policy.PolicyError("the server's policy has expired")
        self.profile = Profile(**body["profile"])

    async def chat(self, prompt: str) -> AsyncIterator[str]:
        """Yield text as it arrives. Raises if the stream is cut short or badly shaped."""
        if self.require_policy and self.profile is None:
            await self._load_policy()
        decoder, sizes, partial = FrameDecoder(), [], b""
        headers = {"Content-Type": "application/json"}
        request = self._http.stream(
            "POST", "/v1/chat", content=pad_request(prompt), headers=headers
        )
        async with request as response:
            if response.status_code != 200:
                await response.aread()
                response.raise_for_status()
            async for data in response.aiter_raw():
                for frame in decoder.feed(data):
                    sizes.append(frame.size)
                    partial += frame.content
                    text, partial = _complete_utf8(partial, final=bool(frame.flags & DONE))
                    if text:
                        yield text
        decoder.close()
        if self.profile:
            check_shape(self.profile, sizes)


def _complete_utf8(data: bytes, *, final: bool) -> tuple[str, bytes]:
    """Decode whole characters and keep a split one for the next frame."""
    if final:
        return data.decode(errors="replace"), b""
    for cut in range(min(3, len(data)) + 1):
        head = data[: len(data) - cut]
        try:
            return head.decode(), data[len(data) - cut :]
        except UnicodeDecodeError:
            continue
    return data.decode(errors="replace"), b""
