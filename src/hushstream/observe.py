"""What the eavesdropper sees for one answer, and features computed from that view only."""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .corpus import Answer
from .shaper import Profile, simulate
from .tap import RECORD_OVERHEAD


def wire_size(frame_size: int) -> int:
    """TLS record length of one frame sent as an HTTP/1.1 chunk."""
    return len(f"{frame_size:x}") + 2 + frame_size + 2 + RECORD_OVERHEAD


@dataclass(frozen=True)
class View:
    """Record lengths and arrival times (seconds after the request)."""

    sizes: np.ndarray
    times: np.ndarray


def simulated_view(answer: Answer, profile: Profile, seed: int = 0) -> View:
    """Predict the wire view of ``answer`` under ``profile``.

    The first (HTTP headers) and last (end of body) records are constant and left out.
    """
    rng = random.Random(f"{seed}/{answer.id}")  # noqa: S311 - simulation, not protection
    frames = simulate(profile, [c.encode() for c in answer.chunks], answer.times, answer.end, rng)
    return View(
        np.array([wire_size(f.size) for _, f in frames], dtype=np.int64),
        np.array([t for t, _ in frames], dtype=np.float64),
    )


def captured_view(response: Sequence[tuple[float, int]]) -> View:
    """The same view from records captured by the tap."""
    body = response[1:-1]
    return View(
        np.array([size for _, size in body], dtype=np.int64),
        np.array([t for t, _ in body], dtype=np.float64),
    )


def summary_features(views: Sequence[View]) -> np.ndarray:
    """Totals, distribution and timing statistics per answer."""
    rows = []
    for v in views:
        gaps = np.diff(v.times) if len(v.times) > 1 else np.zeros(1)
        sizes = v.sizes.astype(float)
        rows.append(
            [
                len(sizes),
                sizes.sum(),
                sizes.mean(),
                sizes.std(),
                *np.percentile(sizes, [10, 25, 50, 75, 90, 100]),
                v.times[0],
                v.times[-1],
                gaps.mean(),
                gaps.std(),
                *np.percentile(gaps, [10, 50, 90, 100]),
                np.corrcoef(sizes[:-1], sizes[1:])[0, 1]
                if len(sizes) > 2 and sizes[:-1].std() > 0 and sizes[1:].std() > 0
                else 0.0,
            ]
        )
    return np.asarray(rows, dtype=np.float32)


def size_text(view: View) -> str:
    """Record sizes as words, for n-gram features."""
    return " ".join(f"s{s}" for s in view.sizes)


def sequence_tensor(views: Sequence[View], length: int) -> np.ndarray:
    """(answers, 3, length): log size, log gap and a mask, cut or zero-padded to ``length``."""
    out = np.zeros((len(views), 3, length), dtype=np.float32)
    for row, v in zip(out, views, strict=True):
        n = min(length, len(v.sizes))
        row[0, :n] = np.log(v.sizes[:n])
        row[1, :n] = np.log1p(np.diff(v.times, prepend=0.0)[:n] * 1000)
        row[2, :n] = 1
    return out
