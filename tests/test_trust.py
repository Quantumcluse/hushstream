import copy
import os
import ssl

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from hushstream import pki, policy
from hushstream.auth import RateLimiter
from hushstream.policy import PolicyError, VersionStore
from hushstream.shaper import PROFILES, Profile

NOW = 1_800_000_000


@pytest.fixture
def signed():
    operator, auditor = Ed25519PrivateKey.generate(), Ed25519PrivateKey.generate()
    audit = {
        "max_budget": 0.1,
        "profiles": [
            {"name": n, "fingerprint": PROFILES[n].fingerprint, "leakage_upper": leak}
            for n, leak in (("hush", 0.02), ("bucket", 0.40))
        ],
    }

    def build(name="hush", signer=operator, audit_signer=auditor, audit=audit, **changes):
        options = {"version": 3, "budget": 0.05, "days": 10, "now": NOW} | changes
        body = policy.make_policy(options.pop("profile", PROFILES[name]), audit, **options)
        return policy.sign("policy", body, signer), policy.sign("audit", audit, audit_signer)

    def check(documents, **options):
        keys = operator.public_key(), auditor.public_key()
        return policy.authorise(*documents, *keys, **({"now": NOW + 60} | options))

    return build, check


def test_valid_policy_is_accepted(signed):
    build, check = signed
    approved = check(build())
    assert approved.profile == PROFILES["hush"]
    assert approved.leakage == 0.02


def test_over_budget_profile_is_refused(signed):
    build, check = signed
    with pytest.raises(PolicyError, match="above the budget"):
        check(build("bucket"))


def test_operator_cannot_raise_the_budget_alone(signed):
    build, check = signed
    for budget in (0.11, 1.0, -1.0):
        with pytest.raises(PolicyError, match="auditor's limit"):
            check(build(budget=budget))


def test_unaudited_parameters_are_refused(signed):
    build, check = signed
    weakened = Profile("hush", frame_size=48, length_step=1, interval_ms=60)
    with pytest.raises(PolicyError, match="never audited"):
        check(build(profile=weakened))


def test_any_edit_breaks_the_signature(signed):
    build, check = signed
    for index, field, value in ((0, "leakage_budget", 1.0), (0, "expires", NOW * 2), (1, "x", 1)):
        documents = copy.deepcopy(build())
        documents[index]["body"][field] = value
        with pytest.raises(PolicyError, match="signature"):
            check(documents)


def test_wrong_signer_and_swapped_kinds_are_refused(signed):
    build, check = signed
    stranger = Ed25519PrivateKey.generate()
    with pytest.raises(PolicyError):
        check(build(signer=stranger))
    with pytest.raises(PolicyError):
        check(build(audit_signer=stranger))
    policy_doc, audit_doc = build()
    with pytest.raises(PolicyError):
        check((audit_doc, policy_doc))
    with pytest.raises(PolicyError):
        check(({**audit_doc, "kind": "policy"}, audit_doc))


def test_expiry_rollback_and_nan(signed):
    build, check = signed
    with pytest.raises(PolicyError, match="validity"):
        check(build(), now=NOW + 11 * 86400)
    with pytest.raises(PolicyError, match="rollback"):
        check(build(version=2), seen_version=3)
    nan = {
        "max_budget": 0.1,
        "profiles": [
            {"name": "hush", "fingerprint": PROFILES["hush"].fingerprint, "leakage_upper": "nan"}
        ],
    }
    with pytest.raises(PolicyError, match="above the budget"):
        check(build(audit=nan))


def test_policy_must_name_its_audit(signed):
    build, check = signed
    policy_doc, _ = build()
    other = {
        "max_budget": 0.1,
        "profiles": [
            {"name": "hush", "fingerprint": PROFILES["hush"].fingerprint, "leakage_upper": 0.0}
        ],
    }
    with pytest.raises(PolicyError, match="different audit"):
        check((policy_doc, build(audit=other)[1]))


def test_version_store_only_moves_forward(tmp_path):
    store = VersionStore(tmp_path / "version")
    assert store.read() == 0
    store.advance(5)
    store.advance(4)
    assert store.read() == 5
    store.path.write_text("junk")
    with pytest.raises(PolicyError):
        store.read()


def test_tokens(tokens):
    token = tokens.issue("hadi", "auditor")
    assert tokens.check(token).role == "auditor"
    assert token.split("_")[2] not in tokens.path.read_text()
    altered = token[:-1] + ("0" if token[-1] != "0" else "1")
    for bad in (altered, "", "hs_x_y", token + "0", token.upper()):
        assert tokens.check(bad) is None
    assert tokens.check(tokens.issue("old", days=-1)) is None
    assert tokens.revoke(token.split("_")[1])
    assert tokens.check(token) is None
    with pytest.raises(ValueError):
        tokens.issue("x", "root")


def test_rate_limiter_refills():
    now = [0.0]
    limiter = RateLimiter(per_minute=60, burst=2, clock=lambda: now[0])
    assert [limiter.allow("a") for _ in range(3)] == [True, True, False]
    assert limiter.allow("b")
    now[0] = 1.0
    assert limiter.allow("a")
    assert not limiter.allow("a")


def test_key_store_is_not_overwritten(state):
    with pytest.raises(pki.KeyStoreError):
        pki.create(state)


def test_encrypted_signing_keys(tmp_path, monkeypatch):
    monkeypatch.setenv(pki.PASSPHRASE_ENV, "correct horse")
    pki.create(tmp_path)
    assert b"ENCRYPTED" in (tmp_path / "operator.key").read_bytes()
    pki.signing_key(tmp_path, "operator")
    monkeypatch.setenv(pki.PASSPHRASE_ENV, "wrong")
    with pytest.raises(pki.KeyStoreError):
        pki.signing_key(tmp_path, "operator")
    monkeypatch.delenv(pki.PASSPHRASE_ENV)
    with pytest.raises(pki.KeyStoreError):
        pki.signing_key(tmp_path, "operator")


@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions")
def test_private_keys_are_private(state):
    assert (state / "ca.key").stat().st_mode & 0o077 == 0


def test_tls_contexts_require_1_3(state):
    for context in (pki.server_context(state), pki.client_context(state / "ca.crt.pem")):
        assert context.minimum_version == ssl.TLSVersion.TLSv1_3
