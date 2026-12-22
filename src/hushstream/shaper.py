"""Traffic shaping: decides the size and the moment of every frame.

One state machine serves both uses. The server drives it with a real clock, and the audit drives
it with recorded token times, so what is audited is what is deployed.
"""

from __future__ import annotations

import hashlib
import json
import random
import secrets
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from .framing import DONE, END, HEADER, Frame


@dataclass(frozen=True)
class Profile:
    """A shaping configuration. Zero switches a mechanism off."""

    name: str
    batch_tokens: int = 1  # release tokens in groups of this size
    random_pad: int = 0  # add 0..n random padding bytes
    bucket: int = 0  # pad each frame up to a multiple of this size
    frame_size: int = 0  # every frame has exactly this size; long content is split
    length_step: int = 0  # add dummy frames until the count is a multiple of this
    interval_ms: int = 0  # send one frame per tick, whether or not a token is ready

    def __post_init__(self) -> None:
        numbers = {k: v for k, v in asdict(self).items() if k != "name"}
        if any(type(v) is not int or v < 0 for v in numbers.values()) or self.batch_tokens < 1:
            raise ValueError(f"invalid shaping profile: {self}")
        if self.frame_size and self.frame_size <= HEADER.size:
            raise ValueError("frame_size leaves no room for content")
        if max(self.frame_size, self.bucket, self.random_pad) > 8192:
            raise ValueError("padding sizes above 8192 bytes are not supported")
        if self.interval_ms and not self.frame_size:
            raise ValueError("a fixed rate needs a fixed frame size")
        if self.frame_size and (self.random_pad or self.bucket):
            raise ValueError("a fixed frame size replaces the other padding modes")

    @property
    def fingerprint(self) -> str:
        """Identifies the parameters, so an audit cannot be reused after they change."""
        fields = {k: v for k, v in asdict(self).items() if k != "name"}
        return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()


PROFILES = {
    p.name: p
    for p in (
        Profile("open"),
        Profile("batch", batch_tokens=8),
        Profile("random", random_pad=32),
        Profile("bucket", bucket=32),
        Profile("uniform", frame_size=32, length_step=64),
        Profile("hush", frame_size=48, length_step=64, interval_ms=60),
    )
}

DEFAULT_PROFILE = "hush"


class Shaper:
    """Turns answer chunks into frames for one response."""

    def __init__(self, profile: Profile, rng: random.Random | None = None) -> None:
        self.profile = profile
        self._rng = rng or secrets.SystemRandom()
        self._pending = bytearray()
        self._tokens = 0
        self._finished = False
        self._done_sent = False
        self.sent = 0
        self.closed = False

    def push(self, chunk: bytes) -> list[Frame]:
        """Accept one token's text and return the frames to send now."""
        self._pending += chunk
        self._tokens += 1
        if self.profile.interval_ms or self._tokens < self.profile.batch_tokens:
            return []
        return self._flush()

    def finish(self) -> list[Frame]:
        """The model stopped. Fixed-rate profiles keep sending through ``tick``."""
        self._finished = True
        if self.profile.interval_ms:
            return []
        frames = self._flush() if self._pending else []
        while not self.closed:
            frames.append(self._closing_frame())
        return frames

    def tick(self) -> Frame:
        """Fixed-rate profiles: the one frame that leaves on this tick."""
        room = self.profile.frame_size - HEADER.size
        content = bytes(self._pending[:room])
        del self._pending[:room]
        if self._finished and not self._pending:
            return self._closing_frame(content)
        return self._emit(content)

    def _flush(self) -> list[Frame]:
        self._tokens = 0
        room = self.profile.frame_size - HEADER.size if self.profile.frame_size else 8000
        frames = [
            self._emit(bytes(self._pending[i : i + room]))
            for i in range(0, max(len(self._pending), 1), room)
        ]
        self._pending.clear()
        return frames

    def _closing_frame(self, content: bytes = b"") -> Frame:
        flags = 0 if self._done_sent else DONE
        self._done_sent = True
        step = self.profile.length_step
        if not step or (self.sent + 1) % step == 0:
            flags |= END
            self.closed = True
        return self._emit(content, flags)

    def _emit(self, content: bytes, flags: int = 0) -> Frame:
        profile, size = self.profile, HEADER.size + len(content)
        if profile.frame_size:
            pad = profile.frame_size - size
        elif profile.bucket:
            pad = -size % profile.bucket
        else:
            pad = self._rng.randint(0, profile.random_pad) if profile.random_pad else 0
        self.sent += 1
        return Frame(content, pad, flags)


def simulate(
    profile: Profile,
    chunks: Sequence[bytes],
    times: Sequence[float],
    end: float,
    rng: random.Random,
) -> list[tuple[float, Frame]]:
    """Run the shaper on recorded token times (seconds since the request arrived)."""
    shaper = Shaper(profile, rng)
    if not profile.interval_ms:
        out = [(t, f) for t, chunk in zip(times, chunks, strict=True) for f in shaper.push(chunk)]
        return out + [(end, f) for f in shaper.finish()]
    out, step, tick, i = [], profile.interval_ms / 1000, 0, 0
    while not shaper.closed:
        now = tick * step
        while i < len(chunks) and times[i] <= now:
            shaper.push(chunks[i])
            i += 1
        if i == len(chunks) and end <= now:
            shaper.finish()
        out.append((now, shaper.tick()))
        tick += 1
    return out
