"""Padded frames carried inside the encrypted stream.

A frame is ``flags(1) | content_len(2) | pad_len(2) | content | padding``. The header and the
padding are encrypted by TLS together with the content, so an observer sees only the total size.
"""

from __future__ import annotations

import struct
from collections.abc import Iterator
from dataclasses import dataclass

HEADER = struct.Struct(">BHH")
DONE = 0x01  # the answer is complete; only dummy frames may follow
END = 0x02  # last frame of the stream
MAX_FRAME = 16_000  # stays inside a single TLS record (2**14 bytes)


class FrameError(ValueError):
    """The byte stream is not a valid sequence of frames."""


@dataclass(frozen=True)
class Frame:
    content: bytes = b""
    pad: int = 0
    flags: int = 0

    @property
    def size(self) -> int:
        return HEADER.size + len(self.content) + self.pad

    def encode(self) -> bytes:
        if self.pad < 0 or self.size > MAX_FRAME:
            raise FrameError(f"frame of {self.size} bytes is outside 0..{MAX_FRAME}")
        return HEADER.pack(self.flags, len(self.content), self.pad) + self.content + bytes(self.pad)


class FrameDecoder:
    """Incremental decoder: TLS and HTTP may split or join frames on the way."""

    def __init__(self) -> None:
        self._buffer = bytearray()
        self.ended = False

    def feed(self, data: bytes) -> Iterator[Frame]:
        self._buffer += data
        while len(self._buffer) >= HEADER.size:
            if self.ended:
                raise FrameError("data after the end frame")
            flags, content_len, pad = HEADER.unpack_from(self._buffer)
            size = HEADER.size + content_len + pad
            if size > MAX_FRAME or flags & ~(DONE | END):
                raise FrameError("malformed frame header")
            if len(self._buffer) < size:
                return
            content = bytes(self._buffer[HEADER.size : HEADER.size + content_len])
            del self._buffer[:size]
            self.ended = bool(flags & END)
            yield Frame(content, pad, flags)
        if self.ended and self._buffer:
            raise FrameError("data after the end frame")

    def close(self) -> None:
        """Raise if the stream stopped early, so truncation is never silent."""
        if not self.ended or self._buffer:
            raise FrameError("stream was truncated")
