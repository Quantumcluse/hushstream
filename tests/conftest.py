import random

import pytest

from hushstream import pki
from hushstream.auth import RateLimiter, TokenStore
from hushstream.corpus import Answer


@pytest.fixture(scope="session")
def state(tmp_path_factory):
    path = tmp_path_factory.mktemp("state")
    pki.create(path)
    return path


@pytest.fixture
def tokens(tmp_path):
    return TokenStore(tmp_path / "tokens.json")


@pytest.fixture
def no_limit():
    return RateLimiter(per_minute=60_000, burst=60_000)


def make_answer(uid: str, words: list[str], step: float = 0.004, topic: str = "health") -> Answer:
    return Answer(
        id=uid,
        topic=topic,
        split="test",
        prompt=f"question {uid}?",
        chunks=words,
        times=[0.02 + i * step for i in range(len(words))],
        end=0.02 + len(words) * step,
        stop="stop",
    )


@pytest.fixture
def answers():
    rng = random.Random(3)
    vocabulary = [
        "the",
        " a",
        " heart",
        " constitutional",
        " é",
        " 漢字",
        "\n",
        " vaccination",
        ".",
    ]
    return [make_answer(str(n), [rng.choice(vocabulary) for _ in range(n)]) for n in (1, 7, 40, 90)]
