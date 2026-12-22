"""Validation on real traffic: replay answers over TLS and record them with the tap."""

from __future__ import annotations

import asyncio
import json
import tempfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from . import pki
from .auth import RateLimiter, TokenStore
from .backend import ReplayBackend
from .client import HushClient
from .corpus import Answer
from .metrics import leakage
from .observe import View, captured_view, simulated_view
from .server import create_app, make_server, running
from .shaper import Profile
from .tap import Observation, Tap


async def capture(
    answers: Sequence[Answer], profile: Profile, parallel: int = 32
) -> dict[str, list[tuple[float, int]]]:
    """Send every question over its own TLS connection, with the original token timing."""
    seen: dict[str, list[tuple[float, int]]] = {}
    with tempfile.TemporaryDirectory() as folder:
        state = Path(folder)
        pki.create(state)
        tokens = TokenStore(state / "tokens.json")
        token = tokens.issue("capture", days=1)
        limiter = RateLimiter(per_minute=10**6, burst=10**6)
        app = create_app(
            profile, ReplayBackend(answers), tokens, limiter=limiter, max_streams=parallel + 1
        )
        async with running(make_server(app, state)) as port:

            async def one(answer: Answer) -> None:
                closed: asyncio.Future[Observation] = asyncio.get_running_loop().create_future()
                tap = Tap(("127.0.0.1", port), on_close=lambda _, o: closed.set_result(o))
                url = f"https://localhost:{await tap.start()}"
                client = HushClient(url, token, state / "ca.crt.pem", require_policy=False)
                async with client:
                    text = "".join([t async for t in client.chat(answer.prompt)])
                if text != answer.text:
                    raise RuntimeError(f"answer {answer.id} arrived damaged")
                seen[answer.id] = (await asyncio.wait_for(closed, 10)).response()
                await tap.stop()

            queue = iter(answers)

            async def worker() -> None:
                for answer in queue:
                    await one(answer)

            await asyncio.gather(*(worker() for _ in range(parallel)))
    return seen


def save(path: Path, seen: dict[str, list[tuple[float, int]]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = {k: [[round(t, 4), s] for t, s in v] for k, v in sorted(seen.items())}
    path.write_text(json.dumps(rows), "utf-8")


def load(path: Path, answers: Sequence[Answer]) -> list[View]:
    rows = json.loads(path.read_text("utf-8"))
    return [captured_view(rows[a.id]) for a in answers]


def agreement(live: Sequence[View], answers: Sequence[Answer], profile: Profile) -> dict:
    """How well the simulation predicted the wire."""
    same, count, errors = 0, 0, []
    for view, answer in zip(live, answers, strict=True):
        expected = simulated_view(answer, profile)
        count += len(expected.sizes) == len(view.sizes)
        if np.array_equal(expected.sizes, view.sizes):
            same += 1
            errors.append(np.abs(expected.times - view.times).mean())
    return {
        "answers": len(live),
        "identical_sizes": same / len(live),
        "identical_count": count / len(live),
        "mean_time_error_ms": 1000 * float(np.mean(errors)) if errors else None,
    }


def evaluate(
    live: Sequence[View], answers: Sequence[Answer], y: np.ndarray, profile: Profile, detector
) -> dict:
    """Compare the wire with the simulation, and the eavesdropper's success on both."""

    def attack(views: Sequence[View]) -> dict:
        found = leakage(y, detector.scores(views))
        return {k: round(found[k], 4) for k in ("accuracy", "accuracy_low", "accuracy_high")}

    simulated = [simulated_view(a, profile) for a in answers]
    return agreement(live, answers, profile) | {
        "live": attack(live),
        "simulated": attack(simulated),
        "frame_difference": [
            len(v.sizes) - len(s.sizes)
            for v, s in zip(live, simulated, strict=True)
            if len(v.sizes) != len(s.sizes)
        ],
    }
