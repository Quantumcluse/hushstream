import json

import numpy as np
import pytest

from hushstream import metrics
from hushstream.corpus import TOPICS, load_answers, save, select_prompts, summary
from hushstream.observe import View, simulated_view, summary_features, wire_size
from hushstream.shaper import PROFILES, Profile


def test_perfect_random_and_bootstrap():
    y = np.repeat(np.arange(4), 50)
    perfect = metrics.leakage(y, np.eye(4)[y])
    assert perfect["accuracy"] == perfect["advantage"] == perfect["advantage_upper"] == 1
    guess = metrics.leakage(y, np.random.default_rng(0).random((200, 4)))
    assert abs(guess["advantage"]) < 0.12
    assert guess["accuracy_low"] < guess["accuracy"] < guess["accuracy_high"]
    constant = metrics.leakage(y, np.tile([1.0, 0, 0, 0], (200, 1)))
    assert constant["advantage"] == 0  # always answering the largest class earns nothing


def test_precision_depends_on_the_base_rate():
    positive = np.array([True] * 100 + [False] * 100)
    score = np.concatenate([np.linspace(0.5, 1, 100), np.linspace(0, 0.6, 100)])
    even = metrics.precision_at_base_rate(positive, score, 0.9, 0.5)
    rare = metrics.precision_at_base_rate(positive, score, 0.9, 0.01)
    assert rare < even <= 1


def test_count_bound():
    def view(n):
        return View(np.full(n, 71), np.arange(n, dtype=float))

    y = np.array([0, 0, 1, 1])
    assert metrics.count_bound([view(64)] * 4, y) == 0.5
    assert metrics.count_bound([view(64), view(64), view(128), view(128)], y) == 1.0


def test_wire_size_counts_http_and_tls_overhead():
    assert wire_size(48) == 2 + 2 + 48 + 2 + 17
    assert wire_size(256) == 3 + 2 + 256 + 2 + 17


def test_features_are_finite_for_every_profile(answers):
    for profile in PROFILES.values():
        views = [simulated_view(a, profile) for a in answers]
        assert np.isfinite(summary_features(views)).all()


def test_prompt_selection_rules():
    rows = [
        ("Which of the following is true?", "virology"),
        ("What does the immune system attack first in the body?", "virology"),
        ("What does the immune system attack first in the lungs?", "virology"),
        ("What is the capital city of the country of France?", "global_facts"),
        ("Too short?", "virology"),
        ("The immune system attacks the virus because it is foreign.", "virology"),
    ]
    prompts = select_prompts(rows, 10)
    assert len(prompts) == 1  # one survivor: the rest need options, are templated or off-topic
    assert prompts[0].topic == "health"


def test_splits_are_disjoint_and_reproducible():
    rows = [(f"{n} question about anatomy that is long enough?", "anatomy") for n in range(50)]
    prompts = select_prompts(rows, 40)
    assert prompts == select_prompts(list(reversed(rows)), 40)
    assert summary(prompts) == {"health": {"train": 24, "val": 8, "test": 8}}
    assert len({p.id for p in prompts}) == 40


def test_corpus_file_round_trip(tmp_path, answers):
    path = tmp_path / "a.jsonl.gz"
    save(path, answers)
    first = path.read_bytes()
    assert load_answers(path) == answers
    save(path, answers)
    assert path.read_bytes() == first


# --- the parts below need the optional machine learning packages ---


@pytest.fixture
def traffic():
    """Two topics whose token lengths differ, as real vocabulary does."""
    from conftest import make_answer

    rng = np.random.default_rng(0)
    words = {"health": ["a", "of", "it", "flu"], "law": [" jurisdiction", " treaty", " the"]}
    return [
        make_answer(f"{t}{n}", list(rng.choice(words[t], 30)), topic=t)
        for n in range(60)
        for t in words
    ]


def test_folds_are_stratified_and_ignore_file_order():
    pytest.importorskip("sklearn")
    from hushstream.auditor import folds

    topics, ids = ["a"] * 50 + ["b"] * 25, [f"{n:03d}" for n in range(75)]
    fold = folds(topics, ids)
    for topic, size in (("a", 10), ("b", 5)):
        assert np.bincount(fold[np.array(topics) == topic]).tolist() == [size] * 5
    back = folds(topics[::-1], ids[::-1])
    assert back[::-1].tolist() == fold.tolist()


@pytest.mark.parametrize("name", ["length", "ngram", "lightgbm", "cnn"])
def test_attackers_learn_open_traffic_and_fail_on_constant_traffic(name, traffic):
    pytest.importorskip("lightgbm")
    pytest.importorskip("torch")
    from hushstream.auditor import ATTACKERS, cross_validate, folds

    y = np.array([int(a.topic == "law") for a in traffic])
    fold = folds([a.topic for a in traffic], [a.id for a in traffic])
    for profile, low, high in ((PROFILES["open"], 0.95, 1.0), (PROFILES["hush"], 0.0, 0.65)):
        views = [simulated_view(a, profile) for a in traffic]
        scores = cross_validate(ATTACKERS[name], views, y, fold)
        assert low <= metrics.leakage(y, scores)["accuracy"] <= high


def test_detector_file_is_bound_to_the_signed_audit(tmp_path, traffic):
    pytest.importorskip("torch")
    from hushstream.auditor import SequenceCNN
    from hushstream.policy import PolicyError
    from hushstream.report import _sha256, load_detector

    views = [simulated_view(a, PROFILES["open"]) for a in traffic]
    y = np.array([int(a.topic == "law") for a in traffic])
    model = SequenceCNN(epochs=2).fit(views, y)
    path = tmp_path / "open.safetensors"
    model.save(path)
    trusted = {"open": _sha256(path)}
    np.testing.assert_allclose(
        load_detector(tmp_path, "open", trusted).scores(views), model.scores(views), rtol=1e-5
    )
    path.write_bytes(path.read_bytes()[:-1] + b"\x01")
    with pytest.raises(PolicyError, match="not the one"):
        load_detector(tmp_path, "open", trusted)
    with pytest.raises(PolicyError, match="no detector"):
        load_detector(tmp_path, "hush", trusted)


def test_audit_reports_the_worst_case_and_needs_every_attacker(tmp_path, answers):
    pytest.importorskip("sklearn")
    from dataclasses import asdict

    from hushstream.report import audit_body

    def result(attacker, seed, upper):
        return {
            "cell": {
                "profile": asdict(Profile("p", bucket=16)),
                "attacker": attacker,
                "seed": seed,
            },
            "result": {"advantage": upper - 0.05, "advantage_upper": upper},
            "corpus_sha256": "x",
        }

    uppers = {"length": 0.1, "ngram": 0.2, "lightgbm": 0.4, "cnn": 0.3}
    results = [result(a, 0, u) for a, u in uppers.items()]
    (row,) = audit_body(results, answers, tmp_path)["profiles"]
    assert (row["leakage_upper"], row["strongest_attacker"]) == (0.4, "lightgbm")
    json.dumps(row)
    with pytest.raises(ValueError, match="every attacker"):
        audit_body(results[:3], answers, tmp_path)


def test_every_topic_is_mapped_once():
    subjects = [s for group in TOPICS.values() for s in group.split()]
    assert len(subjects) == len(set(subjects))


def test_cnn_sees_the_length_of_answers_beyond_its_window():
    pytest.importorskip("torch")
    from hushstream.auditor import SequenceCNN

    views = [View(np.full(n, 71), np.arange(n) * 0.06) for n in (400, 800) * 40]
    y = np.array([0, 1] * 40)
    model = SequenceCNN(epochs=60).fit(views, y)
    assert model.length == SequenceCNN.longest
    assert (model.scores(views).argmax(1) == y).mean() > 0.95


def test_fresh_answers_are_kept_apart_from_training(tmp_path):
    pytest.importorskip("sklearn")
    from dataclasses import asdict

    from conftest import make_answer

    from hushstream.experiments import fresh_path, run_cell

    recorded = [
        make_answer(f"{n}{t}", ["word" * (i + 1)] * (n + 2), topic=t)
        for n in range(15)
        for i, t in enumerate(TOPICS)
    ]
    path = tmp_path / "answers.jsonl.gz"
    cell = {"profile": asdict(PROFILES["open"]), "attacker": "length", "seed": 0}
    cell["fresh_sha256"] = "x"
    save(path, recorded[:80])
    save(fresh_path(path), recorded[80:])
    result = run_cell(str(path), cell)["result"]
    assert np.sum(result["confusion"]) == 40
    save(fresh_path(path), recorded[79:])
    with pytest.raises(ValueError, match="overlap"):
        run_cell(str(path), cell)
