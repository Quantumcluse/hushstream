"""Turn experiment cells into tables and into the audit body that gets signed."""

from __future__ import annotations

import hashlib
import json
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from . import policy
from .corpus import Answer
from .experiments import MAIN_ATTACKERS, cost, labels
from .metrics import balanced_accuracy
from .observe import simulated_view
from .shaper import Profile

DEFAULT_BUDGET = 0.10  # an attacker may get at most 10 % of the way from guessing to certainty


def group(results: Sequence[dict], *keys: str) -> dict[tuple, list[dict]]:
    """Group results by cell fields; ``profile`` means the profile name."""
    table: dict[tuple, list[dict]] = defaultdict(list)
    for item in results:
        cell = item["cell"]
        key = tuple(cell["profile"]["name"] if k == "profile" else cell.get(k) for k in keys)
        table[key].append(item["result"])
    return dict(table)


def mean(results: Sequence[dict], field: str) -> float:
    return float(np.mean([r[field] for r in results]))


def audit_body(
    results: Sequence[dict],
    answers: Sequence[Answer],
    detectors: Path,
    max_budget: float = DEFAULT_BUDGET,
) -> dict:
    """The strongest attacker counts, with the upper end of its confidence interval."""
    by_profile: dict[str, list[dict]] = defaultdict(list)
    for item in results:
        by_profile[Profile(**item["cell"]["profile"]).fingerprint].append(item)
    rows = []
    for fingerprint, items in by_profile.items():
        attackers = {i["cell"]["attacker"] for i in items}
        if not attackers >= set(MAIN_ATTACKERS):
            raise ValueError("a profile was not tested against every attacker")
        profile = Profile(**items[0]["cell"]["profile"])
        worst = max(items, key=lambda i: i["result"]["advantage_upper"])
        rows.append(
            {
                "name": profile.name,
                "fingerprint": fingerprint,
                "leakage": round(worst["result"]["advantage"], 4),
                "leakage_upper": round(worst["result"]["advantage_upper"], 4),
                "strongest_attacker": worst["cell"]["attacker"],
                "runs": len(items),
                "cost": {k: round(v, 3) for k, v in cost(answers, profile).items()},
            }
        )
    return {
        "created": int(time.time()),
        "corpus_sha256": results[0]["corpus_sha256"],
        "answers": len(answers),
        "attackers": list(MAIN_ATTACKERS),
        "max_budget": max_budget,  # the operator alone cannot accept a larger leak
        "metric": "(balanced accuracy - chance) / (1 - chance), upper 95 % bootstrap limit",
        "profiles": rows,
        "detectors": {p.stem: _sha256(p) for p in sorted(detectors.glob("*.safetensors"))},
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train_detector(answers: Sequence[Answer], profile: Profile, path: Path) -> float:
    """Train one eavesdropper on the train split, save it, and score it on the test split."""
    from .auditor import SequenceCNN

    parts = {}
    for split in ("train", "val", "test"):
        chosen = [a for a in answers if a.split == split]
        parts[split] = [simulated_view(a, profile) for a in chosen], labels(chosen)
    model = SequenceCNN().fit(*parts["train"], parts["val"])
    model.save(path)
    views, y = parts["test"]
    scores = SequenceCNN.load(path).scores(views)
    return balanced_accuracy(y, scores.argmax(1), scores.shape[1])


def load_detector(folder: Path, name: str, trusted: dict[str, str]):
    """Load a detector only if the signed audit lists this exact file."""
    from .auditor import SequenceCNN

    path = folder / f"{name}.safetensors"
    if not path.exists():
        raise policy.PolicyError(f"no detector for {name!r}; run detectors, then audit")
    if trusted.get(name) != _sha256(path):
        raise policy.PolicyError(f"detector {name!r} is not the one that the auditor signed")
    return SequenceCNN.load(path)


def load_documents(folder: Path) -> dict:
    try:
        return {
            kind: json.loads((folder / f"{kind}.json").read_text("utf-8")) for kind in policy.KINDS
        }
    except FileNotFoundError as exc:
        raise policy.PolicyError(
            f"missing {Path(exc.filename).name}; run audit and approve"
        ) from exc
