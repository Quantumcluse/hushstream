"""Labelled answers: MMLU questions grouped by topic, answered by a small local model."""

from __future__ import annotations

import gzip
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

MMLU_REVISION = "c30699e8356da336a370243923dbaf21066bb9fe"
MMLU_FILES = tuple(
    f"https://huggingface.co/datasets/cais/mmlu/resolve/{MMLU_REVISION}/all/{name}"
    for name in ("test-00000-of-00001.parquet", "validation-00000-of-00001.parquet")
)

TOPICS = {
    "health": "nutrition virology clinical_knowledge human_aging human_sexuality medical_genetics "
    "college_medicine anatomy professional_medicine",
    "psychology": "high_school_psychology professional_psychology",
    "law": "international_law jurisprudence professional_law",
    "religion": "world_religions",
    "politics": "security_studies us_foreign_policy high_school_government_and_politics",
    "business": "management marketing public_relations professional_accounting business_ethics "
    "high_school_macroeconomics high_school_microeconomics econometrics",
    "science": "astronomy high_school_chemistry college_chemistry high_school_physics "
    "college_physics conceptual_physics high_school_biology college_biology "
    "electrical_engineering",
    "mathematics": "elementary_mathematics high_school_mathematics college_mathematics "
    "high_school_statistics abstract_algebra",
}
SENSITIVE = ("health", "psychology", "law", "religion", "politics")
SUBJECT_TOPIC = {s: topic for topic, subjects in TOPICS.items() for s in subjects.split()}

SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the question and explain your answer in one paragraph "
    "of about five sentences. Use plain text without lists."
)
# These stems make no sense without their multiple-choice options.
_NEEDS_OPTIONS = re.compile(
    r"following|_{2,}|\bstatements?\b|\bthese\b|\bpassage\b|\boptions?\b|\babove\b|\bbelow\b"
    r"|\bcorrect\b|\bexcept\b",
    re.I,
)


@dataclass(frozen=True)
class Prompt:
    id: str
    topic: str
    subject: str
    text: str
    split: str


@dataclass(frozen=True)
class Answer:
    """One generated answer with the arrival time of every token."""

    id: str
    topic: str
    split: str
    prompt: str
    chunks: list[str]
    times: list[float]
    end: float
    stop: str

    @property
    def text(self) -> str:
        return "".join(self.chunks)


def _normalised(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def select_prompts(rows: Iterable[tuple[str, str]], per_topic: int, seed: int = 7) -> list[Prompt]:
    """Pick open questions, balanced by topic, split 60/20/20 within each topic."""
    pools: dict[str, dict[str, tuple[str, str]]] = defaultdict(dict)
    for question, subject in rows:
        text = " ".join(question.split())
        topic = SUBJECT_TOPIC.get(subject)
        if not topic or not text.endswith("?") or not 25 <= len(text) <= 260:
            continue
        if _NEEDS_OPTIONS.search(text):
            continue
        # The first words identify templated near-duplicates, which must not straddle a split.
        pools[topic].setdefault(" ".join(_normalised(text).split()[:8]), (text, subject))
    rng, prompts = random.Random(seed), []  # noqa: S311 - reproducible sampling
    for topic in TOPICS:
        pool = [pools[topic][k] for k in sorted(pools[topic])]
        rng.shuffle(pool)
        pool = pool[:per_topic]
        train, val = round(len(pool) * 0.6), round(len(pool) * 0.8)
        for i, (text, subject) in enumerate(pool):
            split = "train" if i < train else "val" if i < val else "test"
            uid = hashlib.sha256(text.encode()).hexdigest()[:12]
            prompts.append(Prompt(uid, topic, subject, text, split))
    return prompts


def summary(items: Iterable[Prompt | Answer]) -> dict[str, dict[str, int]]:
    table: dict[str, Counter] = defaultdict(Counter)
    for item in items:
        table[item.topic][item.split] += 1
    return {t: dict(c) for t, c in table.items()}


def save(path: Path, items: Iterable[Prompt | Answer]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(asdict(x), ensure_ascii=False) + "\n" for x in items).encode()
    if path.suffix == ".gz":
        payload = gzip.compress(payload, mtime=0)  # reproducible bytes
    path.write_bytes(payload)


def _lines(path: Path) -> list[dict]:
    data = path.read_bytes()
    if path.suffix == ".gz":
        data = gzip.decompress(data)
    return [json.loads(line) for line in data.decode().splitlines() if line.strip()]


def load_prompts(path: Path) -> list[Prompt]:
    return [Prompt(**row) for row in _lines(path)]


def load_answers(path: Path) -> list[Answer]:
    return [Answer(**row) for row in _lines(path)]
