"""Leakage metrics with uncertainty."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .observe import View


def advantage(accuracy: float, chance: float) -> float:
    """Leakage on a 0..1 scale: 0 is guessing, 1 is always right."""
    return (accuracy - chance) / (1 - chance)


def balanced_accuracy(y: np.ndarray, predicted: np.ndarray, classes: int) -> float:
    return float(np.mean([np.mean(predicted[y == c] == c) for c in range(classes)]))


def leakage(
    y: np.ndarray, scores: np.ndarray, rounds: int = 1000, seed: int = 0
) -> dict[str, float]:
    """Balanced accuracy and advantage with a bootstrap interval, stratified by topic."""
    classes, predicted = scores.shape[1], scores.argmax(1)
    chance = 1 / classes
    point = balanced_accuracy(y, predicted, classes)
    rng, hits = np.random.default_rng(seed), predicted == y
    means = np.zeros(rounds)
    for c in range(classes):
        own = hits[y == c]
        means += own[rng.integers(0, len(own), (rounds, len(own)))].mean(1) / classes
    low, high = np.percentile(means, [2.5, 97.5])
    return {
        "accuracy": point,
        "accuracy_low": float(low),
        "accuracy_high": float(high),
        "chance": chance,
        "advantage": advantage(point, chance),
        "advantage_upper": advantage(float(high), chance),
    }


def average_precision(positive: np.ndarray, score: np.ndarray) -> float:
    from sklearn.metrics import average_precision_score

    return float(average_precision_score(positive, score))


def precision_at_base_rate(
    positive: np.ndarray, score: np.ndarray, recall: float, base_rate: float
) -> float:
    """Precision when only ``base_rate`` of all chats are sensitive, at the given recall."""
    threshold = np.quantile(score[positive], 1 - recall, method="lower")
    tpr = np.mean(score[positive] >= threshold)
    fpr = np.mean(score[~positive] >= threshold)
    return float(tpr * base_rate / (tpr * base_rate + fpr * (1 - base_rate)))


def count_bound(views: Sequence[View], y: np.ndarray) -> float:
    """Best balanced accuracy possible for *any* attacker who learns only the record count.

    For the fixed-rate profile all sizes and send times are constants, so the count is the whole
    observation. This is computed on the sample itself, which can only overstate the leak.
    """
    classes, counts = int(y.max()) + 1, np.array([len(v.sizes) for v in views])
    total = 0.0
    for value in np.unique(counts):
        total += max(np.mean(counts[y == c] == value) for c in range(classes))
    return total / classes
