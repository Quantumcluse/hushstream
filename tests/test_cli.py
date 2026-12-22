"""The trust path as an operator would use it: keygen, approve, and what gets refused."""

import json

import pytest

from hushstream import cli, corpus, pki, policy
from hushstream.cli import _authorise, main
from hushstream.shaper import PROFILES


@pytest.fixture
def folder(tmp_path):
    state = tmp_path / "state"
    assert main(["keygen", "--state", str(state)]) == 0
    return state


def publish_audit(state, **leakage):
    rows = [
        {"fingerprint": PROFILES[n].fingerprint, "leakage_upper": v} for n, v in leakage.items()
    ]
    body = {"max_budget": 0.1, "profiles": rows, "detectors": {}}
    signed = policy.sign("audit", body, pki.signing_key(state, "auditor"))
    (state / "audit.json").write_text(json.dumps(signed), "utf-8")


def test_keys_are_never_overwritten(folder, capsys):
    assert main(["keygen", "--state", str(folder)]) == 1
    assert "already holds keys" in capsys.readouterr().err


def test_nothing_runs_without_evidence(folder, capsys):
    assert main(["approve", "--state", str(folder)]) == 1
    assert "run audit" in capsys.readouterr().err
    assert main(["serve", "--replay", "--state", str(folder)]) == 1
    assert "missing" in capsys.readouterr().err


def test_only_a_quiet_profile_can_be_approved(folder, capsys):
    publish_audit(folder, hush=0.05, open=0.4)
    approve = ["approve", "--state", str(folder)]
    assert main([*approve, "--profile", "open"]) == 1
    assert "above the budget" in capsys.readouterr().err
    assert main([*approve, "--profile", "open", "--budget", "1"]) == 1
    assert "auditor's limit" in capsys.readouterr().err
    assert not (folder / "policy.json").exists()
    assert main(approve) == 0
    assert _authorise(folder)[0].profile == PROFILES["hush"]


def test_edited_or_replayed_policy_stops_the_server(folder, capsys):
    publish_audit(folder, hush=0.05)
    approve = ["approve", "--state", str(folder)]
    serve = ["serve", "--replay", "--state", str(folder)]
    path = folder / "policy.json"
    assert main(approve) == 0
    old = path.read_text("utf-8")
    assert main(approve) == 0
    assert _authorise(folder)[0].version == 2
    capsys.readouterr()

    path.write_text(old, "utf-8")
    assert main(serve) == 1
    assert "rollback" in capsys.readouterr().err

    edited = json.loads(old)
    edited["body"]["profile"]["frame_size"] = 0
    path.write_text(json.dumps(edited), "utf-8")
    assert main(serve) == 1
    assert "signature" in capsys.readouterr().err


def test_token_is_printed_once_and_stored_as_a_hash(folder, capsys):
    capsys.readouterr()
    assert main(["token", "--state", str(folder), "--name", "alice"]) == 0
    token = capsys.readouterr().out.strip()
    assert len(token) > 40
    assert token not in (folder / "tokens.json").read_text("utf-8")


def test_published_answers_are_never_changed(tmp_path, monkeypatch, answers):
    raw, published, fresh = (
        tmp_path / n for n in ("raw.jsonl", "answers.jsonl.gz", "fresh.jsonl.gz")
    )
    for name, path in (("RAW_ANSWERS", raw), ("ANSWERS", published), ("FRESH", fresh)):
        monkeypatch.setattr(cli, name, path)
    corpus.save(raw, answers[:2])
    assert main(["pack"]) == 0
    before = published.read_bytes()
    assert main(["pack"]) == 0
    assert not fresh.exists()
    corpus.save(raw, answers)
    assert main(["pack"]) == 0
    assert published.read_bytes() == before
    assert {a.id for a in corpus.load_answers(fresh)} == {a.id for a in answers[2:]}
