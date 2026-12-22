"""Bearer tokens with roles, revocation and rate limiting.

Tokens are 256-bit random values, so a plain SHA-256 is enough at rest: unlike a password, there
is nothing to guess. The file never contains a usable token.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import time
from dataclasses import dataclass
from pathlib import Path

ROLES = ("user", "auditor")
_TOKEN = re.compile(r"hs_([0-9a-f]{12})_([0-9a-f]{64})")


@dataclass(frozen=True)
class Principal:
    token_id: str
    name: str
    role: str


class TokenStore:
    def __init__(self, path: Path) -> None:
        self.path = path

    def _read(self) -> dict:
        return json.loads(self.path.read_text("utf-8")) if self.path.exists() else {}

    def _write(self, entries: dict) -> None:
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(entries, indent=2), "utf-8")
        os.replace(temporary, self.path)

    def issue(self, name: str, role: str = "user", days: float = 30) -> str:
        """Create a token. It is shown once and cannot be recovered."""
        if role not in ROLES:
            raise ValueError(f"unknown role {role!r}")
        token_id, secret = secrets.token_hex(6), secrets.token_hex(32)
        entries = self._read()
        entries[token_id] = {
            "name": name,
            "role": role,
            "sha256": hashlib.sha256(secret.encode()).hexdigest(),
            "expires": int(time.time() + days * 86400),
        }
        self._write(entries)
        return f"hs_{token_id}_{secret}"

    def revoke(self, token_id: str) -> bool:
        entries = self._read()
        found = entries.pop(token_id, None) is not None
        if found:
            self._write(entries)
        return found

    def check(self, token: str) -> Principal | None:
        match = _TOKEN.fullmatch(token)
        if not match:
            return None
        token_id, secret = match.groups()
        entry = self._read().get(token_id)
        expected = entry["sha256"] if entry else "0" * 64
        matches = hmac.compare_digest(hashlib.sha256(secret.encode()).hexdigest(), expected)
        if not (entry and matches and time.time() < entry["expires"]):
            return None
        return Principal(token_id, entry["name"], entry["role"])


class RateLimiter:
    """Token bucket per caller, held in memory."""

    def __init__(self, per_minute: int, burst: int, clock=time.monotonic) -> None:
        self.rate, self.burst, self.clock = per_minute / 60, burst, clock
        self._state: dict[str, tuple[float, float]] = {}

    def allow(self, key: str) -> bool:
        now = self.clock()
        if len(self._state) > 10_000:  # forget callers whose bucket is full again
            full_after = self.burst / self.rate
            self._state = {k: v for k, v in self._state.items() if now - v[1] < full_after}
        level, last = self._state.get(key, (float(self.burst), now))
        level = min(self.burst, level + (now - last) * self.rate)
        allowed = level >= 1
        self._state[key] = (level - allowed, now)
        return allowed
