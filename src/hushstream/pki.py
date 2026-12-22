"""Keys and certificates: a private CA, the server certificate and two signing identities.

The *operator* signs the traffic policy and the *auditor* signs leakage reports. They are separate
keys so that nobody can both weaken the defence and certify that it is fine.
"""

from __future__ import annotations

import datetime as dt
import ipaddress
import os
import ssl
import subprocess  # nosec B404 - fixed command, see _restrict
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed25519
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

ROLES = ("operator", "auditor")
PASSPHRASE_ENV = "HUSHSTREAM_KEY_PASSPHRASE"  # noqa: S105 - name of a variable, not a secret


class KeyStoreError(RuntimeError):
    """Keys are missing, unreadable or would be overwritten."""


def _restrict(path: Path) -> None:
    """Only the current user may read a private key."""
    if os.name == "nt":
        user = f"{os.environ.get('USERDOMAIN', '.')}\\{os.environ['USERNAME']}"
        subprocess.run(  # noqa: S603
            ["icacls", str(path), "/inheritance:r", "/grant:r", f"{user}:F"],  # noqa: S607
            check=True,
            capture_output=True,
        )
    else:
        path.chmod(0o600)


def _passphrase() -> bytes | None:
    value = os.environ.get(PASSPHRASE_ENV)
    return value.encode() if value else None


def _write_key(path: Path, key, *, encrypt: bool = True) -> None:
    secret = _passphrase() if encrypt else None
    path.touch(mode=0o600)
    _restrict(path)
    path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.BestAvailableEncryption(secret)
            if secret
            else serialization.NoEncryption(),
        )
    )


def _load_key(path: Path):
    secret = _passphrase()
    data = path.read_bytes()
    try:
        return serialization.load_pem_private_key(data, secret if b"ENCRYPTED" in data else None)
    except (TypeError, ValueError) as exc:
        raise KeyStoreError(f"cannot open {path.name}: wrong or missing {PASSPHRASE_ENV}") from exc


def _name(common_name: str) -> x509.Name:
    return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, common_name)])


def _certificate(subject, issuer, public_key, signer, days: int) -> x509.CertificateBuilder:
    now = dt.datetime.now(dt.UTC)
    return (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(public_key)
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - dt.timedelta(minutes=5))
        .not_valid_after(now + dt.timedelta(days=days))
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(public_key), critical=False)
        .add_extension(
            x509.AuthorityKeyIdentifier.from_issuer_public_key(signer.public_key()), critical=False
        )
    )


def _usage(*, ca: bool) -> x509.KeyUsage:
    return x509.KeyUsage(
        digital_signature=not ca,
        key_cert_sign=ca,
        crl_sign=ca,
        content_commitment=False,
        key_encipherment=False,
        data_encipherment=False,
        key_agreement=False,
        encipher_only=False,
        decipher_only=False,
    )


def create(state: Path) -> None:
    """Create every key and certificate. Refuses to replace an existing key store."""
    state.mkdir(parents=True, exist_ok=True)
    if (state / "ca.key").exists():
        raise KeyStoreError(f"{state} already holds keys")
    ca_key, server_key = (ec.generate_private_key(ec.SECP256R1()) for _ in range(2))
    ca_name = _name("Hushstream local CA")
    ca = (
        _certificate(ca_name, ca_name, ca_key.public_key(), ca_key, 365)
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .add_extension(_usage(ca=True), critical=True)
        .sign(ca_key, hashes.SHA256())
    )
    names = [x509.DNSName("localhost"), x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]
    server = (
        _certificate(_name("localhost"), ca_name, server_key.public_key(), ca_key, 90)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(_usage(ca=False), critical=True)
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
        .add_extension(x509.SubjectAlternativeName(names), critical=False)
        .sign(ca_key, hashes.SHA256())
    )
    _write_key(state / "server.key", server_key, encrypt=False)  # the service starts unattended
    (state / "ca.crt.pem").write_bytes(ca.public_bytes(serialization.Encoding.PEM))
    (state / "server.crt.pem").write_bytes(server.public_bytes(serialization.Encoding.PEM))
    for role in ROLES:
        key = ed25519.Ed25519PrivateKey.generate()
        _write_key(state / f"{role}.key", key)
        (state / f"{role}.pub.pem").write_bytes(
            key.public_key().public_bytes(
                serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
            )
        )
    _write_key(state / "ca.key", ca_key)  # last: its presence marks a complete store


def signing_key(state: Path, role: str) -> ed25519.Ed25519PrivateKey:
    return _load_key(state / f"{role}.key")


def verify_key(state: Path, role: str) -> ed25519.Ed25519PublicKey:
    return serialization.load_pem_public_key((state / f"{role}.pub.pem").read_bytes())


def server_context(state: Path) -> ssl.SSLContext:
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_3
    context.num_tickets = 0  # tickets would add records of their own to the response
    context.load_cert_chain(state / "server.crt.pem", state / "server.key")
    return context


def client_context(ca_file: Path) -> ssl.SSLContext:
    """Trusts only the project CA, checks the host name and accepts only TLS 1.3."""
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.minimum_version = ssl.TLSVersion.TLSv1_3
    context.load_verify_locations(ca_file)
    return context
