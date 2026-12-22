"""Reproducible experiments. Every cell is independent, cached and written as JSON."""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from .corpus import SENSITIVE, TOPICS, Answer, load_answers
from .framing import HEADER
from .metrics import average_precision, count_bound, leakage, precision_at_base_rate
from .observe import View, simulated_view
from .shaper import PROFILES, Profile, simulate

CLASSES = tuple(TOPICS)
GROUPS = ("main", "naive", "control", "features", "length_step")
MAIN_ATTACKERS = ("length", "ngram", "lightgbm", "cnn")


def labels(answers: Sequence[Answer]) -> np.ndarray:
    return np.array([CLASSES.index(a.topic) for a in answers])


def cost(answers: Sequence[Answer], profile: Profile) -> dict[str, float]:
    """Bandwidth and delay compared with sending every token at once, unpadded."""
    import random

    sent = plain = 0
    delays, first, tails = [], [], []
    for a in answers:
        chunks = [c.encode() for c in a.chunks]
        frames = simulate(profile, chunks, a.times, a.end, random.Random(a.id))  # noqa: S311
        sent += sum(f.size for _, f in frames)
        plain += sum(len(c) + HEADER.size for c in chunks) + HEADER.size
        arrived = np.cumsum([len(f.content) for _, f in frames])
        when = np.array([t for t, _ in frames])
        index = np.searchsorted(arrived, np.cumsum([len(c) for c in chunks]))
        lag = when[index] - np.array(a.times)
        delays.append(lag.mean())
        first.append(lag[0])
        tails.append(when[-1] - when[index[-1]])
    return {
        "bandwidth": sent / plain,
        "mean_delay_ms": 1000 * float(np.mean(delays)),
        "p95_delay_ms": 1000 * float(np.percentile(delays, 95)),
        "first_token_delay_ms": 1000 * float(np.mean(first)),
        "tail_seconds": float(np.mean(tails)),
    }


def _hide(views: list[View], keep: str) -> list[View]:
    """Feature ablation: erase times or sizes from the attacker's view."""
    if keep == "sizes":
        return [View(v.sizes, np.arange(len(v.sizes), dtype=float)) for v in views]
    if keep == "times":
        return [View(np.full_like(v.sizes, 100), v.times) for v in views]
    return views


def run_cell(corpus_path: str, cell: dict) -> dict:
    """One (profile, attacker, seed) measurement by cross-validation."""
    try:
        import torch

        torch.set_num_threads(1)
    except ImportError:
        pass
    from .auditor import ATTACKERS, cross_validate, folds

    started = time.perf_counter()
    answers = load_answers(Path(corpus_path))
    profile, seed = Profile(**cell["profile"]), cell["seed"]
    y = labels(answers)
    fold = folds([a.topic for a in answers], [a.id for a in answers], seed=seed)
    views = _hide([simulated_view(a, profile, seed) for a in answers], cell.get("keep", "all"))
    trained_on = views
    if cell.get("naive"):  # the attacker does not know about the defence
        trained_on = [simulated_view(a, PROFILES["open"], seed) for a in answers]
    if cell.get("shuffle"):  # control: no real link between traffic and label
        y = np.random.default_rng(seed).permutation(y)
    scores = cross_validate(
        ATTACKERS[cell["attacker"]], trained_on, y, fold, seed,
        test_views=views if cell.get("naive") else None,
    )  # fmt: skip
    sensitive = np.isin(y, [CLASSES.index(t) for t in SENSITIVE])
    risk = scores[:, [CLASSES.index(t) for t in SENSITIVE]].sum(1)
    result = leakage(y, scores)
    result |= {
        "sensitive_ap": average_precision(sensitive, risk),
        "sensitive_base": float(sensitive.mean()),
        "precision_1pct_recall10": precision_at_base_rate(sensitive, risk, 0.10, 0.01),
        "recall_per_topic": {
            c: float(np.mean(scores.argmax(1)[y == i] == i)) for i, c in enumerate(CLASSES)
        },
        "confusion": np.histogram2d(
            y, scores.argmax(1), bins=[np.arange(len(CLASSES) + 1)] * 2
        )[0].astype(int).tolist(),
        "count_bound": count_bound(views, y),
        "seconds": round(time.perf_counter() - started, 1),
    }  # fmt: skip
    return {"cell": cell, "result": result}


def cells(group: str, seeds: Sequence[int] = (0, 1, 2)) -> list[dict]:
    def cell(profile: Profile, attacker: str, seed: int, **extra) -> dict:
        return {"group": group, "profile": asdict(profile), "attacker": attacker,
                "seed": seed, **extra}  # fmt: skip

    if group == "main":
        return [cell(p, a, s) for p in PROFILES.values() for a in MAIN_ATTACKERS for s in seeds]
    if group == "naive":
        return [
            cell(p, a, s, naive=True)
            for p in PROFILES.values() for a in ("ngram", "lightgbm") for s in seeds
        ]  # fmt: skip
    if group == "control":
        return [cell(PROFILES["open"], a, s, shuffle=True) for a in MAIN_ATTACKERS for s in seeds]
    if group == "features":
        return [
            cell(PROFILES[p], a, s, keep=k)
            for p in ("open", "uniform") for k in ("sizes", "times")
            for a in ("lightgbm", "cnn") for s in seeds
        ]  # fmt: skip
    if group == "length_step":
        return [
            cell(replace(PROFILES["hush"], name=f"hush-{n}", length_step=n), a, s)
            for n in (0, 16, 64, 128, 256) for a in ("length", "lightgbm") for s in seeds
        ]  # fmt: skip
    raise ValueError(f"unknown experiment group {group!r}")


def cell_id(cell: dict, corpus_sha: str) -> str:
    text = json.dumps([cell, corpus_sha], sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def run(groups: Sequence[str], corpus_path: Path, out: Path, workers: int = 4) -> list[dict]:
    """Run all missing cells and return every result of the requested groups."""
    corpus_sha = hashlib.sha256(corpus_path.read_bytes()).hexdigest()
    out.mkdir(parents=True, exist_ok=True)
    wanted = {cell_id(c, corpus_sha): c for g in groups for c in cells(g)}
    missing = {i: c for i, c in wanted.items() if not (out / f"{i}.json").exists()}
    if missing:
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[name] = "1"  # inherited by the workers: one core per cell
        # Quick attackers first, so that a problem shows early.
        missing = dict(sorted(missing.items(), key=lambda x: x[1]["attacker"] == "cnn"))
        with ProcessPoolExecutor(workers) as pool:
            jobs = {pool.submit(run_cell, str(corpus_path), c): i for i, c in missing.items()}
            for n, job in enumerate(as_completed(jobs), 1):
                result = job.result() | {"corpus_sha256": corpus_sha}
                (out / f"{jobs[job]}.json").write_text(json.dumps(result), "utf-8")
                c, r = result["cell"], result["result"]
                print(
                    f"[{n}/{len(missing)}] {c['group']:11s} {c['profile']['name']:8s} "
                    f"{c['attacker']:8s} s{c['seed']} acc {r['accuracy']:.3f} "
                    f"adv {r['advantage']:+.3f} ({r['seconds']:.0f}s)",
                    flush=True,
                )
    return [json.loads((out / f"{i}.json").read_text("utf-8")) for i in wanted]
