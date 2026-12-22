"""The eavesdropper's view: a TCP relay that records TLS record headers.

It holds no keys. It forwards bytes unchanged and notes only what anyone on the path can read:
direction, time, record type and record length.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Callable
from dataclasses import dataclass, field

APPLICATION_DATA = 23
RECORD_OVERHEAD = 17  # TLS 1.3: 1 byte inner content type + 16 byte AEAD tag


@dataclass(frozen=True)
class Record:
    time: float
    from_server: bool
    kind: int
    length: int


class RecordParser:
    """Reads the 5-byte cleartext header of each TLS record and skips the ciphertext."""

    def __init__(self) -> None:
        self._header = bytearray()
        self._skip = 0

    def feed(self, data: bytes) -> list[tuple[int, int]]:
        found, i = [], 0
        while i < len(data):
            if self._skip:
                step = min(self._skip, len(data) - i)
                self._skip -= step
                i += step
                continue
            take = min(5 - len(self._header), len(data) - i)
            self._header += data[i : i + take]
            i += take
            if len(self._header) == 5:
                kind, length = self._header[0], int.from_bytes(self._header[3:5])
                if not 20 <= kind <= 24 or self._header[1] != 3:
                    raise ValueError("not a TLS record stream")
                found.append((kind, length))
                self._skip = length
                self._header.clear()
        return found


@dataclass
class Observation:
    """Everything seen on one connection."""

    records: list[Record] = field(default_factory=list)

    def response(self) -> list[tuple[float, int]]:
        """(seconds since the request, length) of the server records after the last request."""
        data = [r for r in self.records if r.kind == APPLICATION_DATA]
        requests = [i for i, r in enumerate(data) if not r.from_server]
        if not requests:
            return []
        start = data[requests[-1]].time
        return [(r.time - start, r.length) for r in data[requests[-1] + 1 :]]


class Tap:
    """Relay ``listen -> upstream`` and keep an observation per connection."""

    def __init__(
        self,
        upstream: tuple[str, int],
        on_record: Callable[[int, Record], None] | None = None,
        on_close: Callable[[int, Observation], None] | None = None,
    ) -> None:
        self.upstream, self.on_record, self.on_close = upstream, on_record, on_close
        self._count = 0
        self._server: asyncio.Server | None = None

    async def start(self, host: str = "127.0.0.1", port: int = 0) -> int:
        self._server = await asyncio.start_server(self._connection, host, port)
        return self._server.sockets[0].getsockname()[1]

    async def stop(self) -> None:
        if self._server:
            self._server.close()
            await self._server.wait_closed()

    async def _connection(self, reader, writer) -> None:
        number, self._count = self._count, self._count + 1
        observation = Observation()
        try:
            up_reader, up_writer = await asyncio.open_connection(*self.upstream)
        except OSError:
            writer.close()
            return
        await asyncio.gather(
            self._relay(reader, up_writer, observation, number, from_server=False),
            self._relay(up_reader, writer, observation, number, from_server=True),
        )
        if self.on_close:
            self.on_close(number, observation)

    async def _relay(self, reader, writer, observation, number, *, from_server) -> None:
        parser = RecordParser()
        with contextlib.suppress(ConnectionError):
            while data := await reader.read(65536):
                now = time.perf_counter()
                for kind, length in parser.feed(data):
                    record = Record(now, from_server, kind, length)
                    observation.records.append(record)
                    if self.on_record:
                        self.on_record(number, record)
                writer.write(data)
                await writer.drain()
        with contextlib.suppress(ConnectionError, OSError):
            writer.close()
            await writer.wait_closed()
