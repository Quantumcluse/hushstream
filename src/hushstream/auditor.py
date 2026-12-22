"""The leakage auditor: models that guess the topic of a chat from its encrypted traffic.

The auditor plays the strongest attacker we can afford. It is retrained on the traffic of every
profile, because an attacker who knows the defence would do the same.
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from .observe import View, sequence_tensor, size_text, summary_features


class LengthOnly:
    """Baseline: record count, byte total and duration."""

    name = "length"

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed

    def fit(self, views: Sequence[View], y: np.ndarray, val=None) -> LengthOnly:
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        self.model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        self.model.fit(self._features(views), y)
        return self

    @staticmethod
    def _features(views):
        return summary_features(views)[:, [0, 1, 11]]

    def scores(self, views: Sequence[View]) -> np.ndarray:
        return self.model.predict_proba(self._features(views))


class Ngram:
    """Linear model on 1-3-grams of record sizes: which token lengths follow each other."""

    name = "ngram"

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed

    def fit(self, views: Sequence[View], y: np.ndarray, val=None) -> Ngram:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import SGDClassifier
        from sklearn.pipeline import make_pipeline

        self.model = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 3), min_df=2, sublinear_tf=True, token_pattern=r"\S+"),  # noqa: S106
            SGDClassifier(loss="log_loss", alpha=1e-4, max_iter=60, random_state=self.seed),
        )
        self.model.fit([size_text(v) for v in views], y)
        return self

    def scores(self, views: Sequence[View]) -> np.ndarray:
        return self.model.predict_proba([size_text(v) for v in views])


class Boosted:
    """Gradient boosting on summary statistics plus the start of the size and time sequences."""

    name = "lightgbm"

    def __init__(self, seed: int = 0, prefix: int = 96) -> None:
        self.seed, self.prefix = seed, prefix

    def _features(self, views):
        sequence = sequence_tensor(views, self.prefix)[:, :2].reshape(len(views), -1)
        return np.hstack([summary_features(views), sequence])

    def fit(self, views: Sequence[View], y: np.ndarray, val=None) -> Boosted:
        import lightgbm as lgb

        self.model = lgb.LGBMClassifier(
            n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=15,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.4, reg_lambda=1.0,
            random_state=self.seed, n_jobs=1, verbose=-1,
        )  # fmt: skip
        if val is None:
            self.model.fit(self._features(views), y)
        else:
            stop = lgb.early_stopping(30, verbose=False)
            self.model.fit(
                self._features(views), y, eval_X=self._features(val[0]), eval_y=val[1],
                callbacks=[stop],
            )  # fmt: skip
        return self

    def scores(self, views: Sequence[View]) -> np.ndarray:
        return self.model.predict_proba(self._features(views))


def _network(classes: int, width: int = 64, vocabulary: int = 512):
    """1D CNN: an embedding of the exact record size next to size, gap and mask channels."""
    import torch
    from torch import nn

    class SizeCNN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocabulary, 24, padding_idx=0)
            self.convs = nn.ModuleList(nn.Conv1d(27, width, k, padding=k // 2) for k in (1, 3, 5))
            self.drop = nn.Dropout(0.4)
            self.head = nn.Linear(width * 6 + 1, classes)

        def forward(self, sizes, channels, total):
            mask = channels[:, 2:3]
            x = torch.cat([self.embed(sizes).transpose(1, 2), channels], 1)
            x = torch.cat([torch.relu(conv(x)) for conv in self.convs], 1) * mask
            count = mask.sum(2).clamp(min=1)
            pooled = torch.cat([x.amax(2), x.sum(2) / count], 1)
            return self.head(torch.cat([self.drop(pooled), total], 1))

    return SizeCNN()


class SequenceCNN:
    """Neural attacker that learns its own patterns from the size and time sequence."""

    name = "cnn"
    longest = 320

    def __init__(self, seed: int = 0, length: int = 0, epochs: int = 40) -> None:
        self.seed, self.length, self.epochs = seed, length, epochs

    def _tensors(self, views):
        import torch

        channels = sequence_tensor(views, self.length)
        sizes = np.zeros((len(views), self.length), dtype=np.int64)
        for row, view in zip(sizes, views, strict=True):
            n = min(self.length, len(view.sizes))
            row[:n] = np.clip(view.sizes[:n], 1, 511)
        channels[:, :2] = (channels[:, :2] - self.mean) / self.std * channels[:, 2:]
        # The real record count, also for answers that are longer than the input window.
        total = np.log([[len(v.sizes)] for v in views])
        total = ((total - self.count[0]) / self.count[1]).astype(np.float32)
        return torch.from_numpy(sizes), torch.from_numpy(channels), torch.from_numpy(total)

    def fit(self, views: Sequence[View], y: np.ndarray, val=None) -> SequenceCNN:
        import torch
        from torch.nn.functional import cross_entropy

        torch.manual_seed(self.seed)
        self.length = self.length or min(self.longest, max(len(v.sizes) for v in views))
        raw = sequence_tensor(views, self.length)
        present = raw[:, 2] > 0
        self.mean = np.array([[raw[:, c][present].mean()] for c in (0, 1)], dtype=np.float32)
        self.std = np.array([[raw[:, c][present].std() + 1e-3] for c in (0, 1)], dtype=np.float32)
        counts = np.log([len(v.sizes) for v in views])
        self.count = [float(counts.mean()), float(counts.std() + 1e-3)]
        inputs = self._tensors(views)
        target = torch.from_numpy(np.asarray(y, dtype=np.int64))
        self.classes = int(target.max()) + 1
        net = _network(self.classes)
        optimiser = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-2)
        best, best_loss, patience = None, float("inf"), 0
        for _ in range(self.epochs):
            net.train()
            for batch in torch.randperm(len(target)).split(64):
                optimiser.zero_grad()
                loss = cross_entropy(net(*(x[batch] for x in inputs)), target[batch])
                loss.backward()
                optimiser.step()
            if val is None:
                continue
            self.net = net
            p = self.scores(val[0])[np.arange(len(val[1])), val[1]]
            val_loss = -np.log(np.clip(p, 1e-9, 1)).mean()
            if val_loss < best_loss - 1e-3:
                best_loss, patience = val_loss, 0
                best = {k: v.clone() for k, v in net.state_dict().items()}
            elif (patience := patience + 1) >= 6:
                break
        if best:
            net.load_state_dict(best)
        self.net = net
        return self

    def scores(self, views: Sequence[View]) -> np.ndarray:
        import torch

        self.net.eval()
        with torch.no_grad():
            return torch.softmax(self.net(*self._tensors(views)), 1).numpy()

    def save(self, path: Path) -> None:
        """Store plain tensors. Unlike a pickle, the file cannot run code when it is opened."""
        from safetensors.torch import save_file

        meta = {
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "count": self.count,
            "length": self.length,
            "classes": self.classes,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file(self.net.state_dict(), str(path), {"hushstream": json.dumps(meta)})

    @classmethod
    def load(cls, path: Path) -> SequenceCNN:
        from safetensors import safe_open

        with safe_open(str(path), framework="pt") as handle:
            meta = json.loads(handle.metadata()["hushstream"])
            weights = {k: handle.get_tensor(k) for k in handle.keys()}  # noqa: SIM118
        model = cls(length=meta["length"])
        model.mean = np.array(meta["mean"], dtype=np.float32)
        model.std = np.array(meta["std"], dtype=np.float32)
        model.count = meta["count"]
        model.classes = meta["classes"]
        model.net = _network(model.classes)
        model.net.load_state_dict(weights)
        return model


ATTACKERS: dict[str, Callable[..., object]] = {
    c.name: c for c in (LengthOnly, Ngram, Boosted, SequenceCNN)
}


def folds(topics: Sequence[str], ids: Sequence[str], k: int = 5, seed: int = 0) -> np.ndarray:
    """Stratified fold number per answer. Independent of file order."""
    fold = np.zeros(len(ids), dtype=int)
    rng = random.Random(seed)  # noqa: S311 - reproducible split
    for topic in sorted(set(topics)):
        members = sorted((i for i, t in enumerate(topics) if t == topic), key=lambda i: ids[i])
        rng.shuffle(members)
        for position, i in enumerate(members):
            fold[i] = position % k
    return fold


def cross_validate(
    make: Callable[[int], object],
    views: Sequence[View],
    y: np.ndarray,
    fold: np.ndarray,
    seed: int = 0,
    test_views: Sequence[View] | None = None,
) -> np.ndarray:
    """Out-of-fold class probabilities; the next fold is used for early stopping.

    ``test_views`` replaces the traffic seen at test time, to model an attacker who was trained on
    other traffic than the one attacked.
    """
    k, out = fold.max() + 1, np.zeros((len(y), y.max() + 1))
    attacked = views if test_views is None else test_views
    for f in range(k):
        test, val = fold == f, fold == (f + 1) % k
        train = ~(test | val)

        def pick(source, mask):
            return [source[i] for i in np.flatnonzero(mask)]

        model = make(seed + f).fit(pick(views, train), y[train], (pick(views, val), y[val]))
        out[test] = model.scores(pick(attacked, test))
    return out
