"""Signed audit reports and traffic policies.

The server starts only if all of this holds:

* the operator signed the policy, it has not expired and is not older than one already seen;
* the auditor signed the leakage report that the policy names by hash;
* the report covers the exact parameters of the active profile;
* the measured leakage is within the policy's budget.

Everything fails closed: an unsigned, edited, expired, rolled-back or over-budget policy stops
the service rather than silently running without protection.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from .shaper import Profile

KINDS = ("policy", "audit")


class PolicyError(RuntimeError):
    """The policy or its evidence cannot be trusted."""


def canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def sign(kind: str, body: dict, key: Ed25519PrivateKey) -> dict:
    """The document kind is signed too, so an audit can never pass as a policy."""
    signature = key.sign(b"hushstream/" + kind.encode() + b"/v1\n" + canonical(body))
    return {"kind": kind, "body": body, "signature": base64.b64encode(signature).decode()}


def verify(kind: str, document: dict, key: Ed25519PublicKey) -> dict:
    try:
        if document["kind"] != kind:
            raise PolicyError(f"expected a {kind} document")
        signature = base64.b64decode(document["signature"], validate=True)
        key.verify(
            signature, b"hushstream/" + kind.encode() + b"/v1\n" + canonical(document["body"])
        )
        return document["body"]
    except InvalidSignature:
        raise PolicyError(f"the {kind} signature is not valid") from None
    except (KeyError, TypeError, ValueError) as exc:
        raise PolicyError(f"malformed {kind} document") from exc


def make_policy(
    profile: Profile,
    audit: dict,
    *,
    version: int,
    budget: float,
    days: float = 30,
    now: float | None = None,
) -> dict:
    now = time.time() if now is None else now
    return {
        "version": version,
        "profile": asdict(profile),
        "leakage_budget": budget,
        "audit_sha256": digest(audit),
        "issued": int(now),
        "expires": int(now + days * 86400),
    }


@dataclass(frozen=True)
class Approved:
    profile: Profile
    version: int
    expires: int
    leakage: float
    budget: float


def authorise(
    policy_doc: dict,
    audit_doc: dict,
    operator: Ed25519PublicKey,
    auditor: Ed25519PublicKey,
    *,
    seen_version: int = 0,
    now: float | None = None,
) -> Approved:
    """Return the approved profile or raise ``PolicyError``."""
    now = time.time() if now is None else now
    policy = verify("policy", policy_doc, operator)
    audit = verify("audit", audit_doc, auditor)
    try:
        profile = Profile(**policy["profile"])
        version, budget = policy["version"], policy["leakage_budget"]
        if not policy["issued"] <= now + 300 or now >= policy["expires"]:
            raise PolicyError("the policy is outside its validity period")
        if version < seen_version:
            raise PolicyError(f"policy version {version} is older than {seen_version} (rollback)")
        if policy["audit_sha256"] != digest(audit):
            raise PolicyError("the policy refers to a different audit report")
        limit = float(audit["max_budget"])
        if not 0 <= budget <= limit:
            raise PolicyError(f"budget {budget} exceeds the auditor's limit of {limit}")
        results = {r["fingerprint"]: r for r in audit["profiles"]}
        result = results.get(profile.fingerprint)
        if result is None:
            raise PolicyError(f"profile {profile.name!r} was never audited with these parameters")
        leakage = float(result["leakage_upper"])
        if not leakage <= budget:
            raise PolicyError(
                f"profile {profile.name!r} leaks {leakage:.3f}, above the budget of {budget:.3f}"
            )
    except (KeyError, TypeError, ValueError) as exc:
        raise PolicyError("malformed policy or audit body") from exc
    return Approved(profile, version, policy["expires"], leakage, budget)


class VersionStore:
    """Remembers the highest policy version, to reject a replayed older policy."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def read(self) -> int:
        if not self.path.exists():
            return 0
        try:
            return int(self.path.read_text())
        except ValueError as exc:
            raise PolicyError("the policy version record is damaged") from exc

    def advance(self, version: int) -> None:
        if version > self.read():
            temporary = self.path.with_suffix(".tmp")
            temporary.write_text(str(version))
            os.replace(temporary, self.path)
