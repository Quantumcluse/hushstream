"""Real sockets, real TLS: client -> tap -> server."""

import asyncio
import contextlib
import dataclasses
import ssl

import httpx
import pytest

from hushstream import pki, policy
from hushstream.auth import RateLimiter
from hushstream.backend import ReplayBackend
from hushstream.client import ConformanceError, HushClient, check_shape, pad_request
from hushstream.framing import FrameError
from hushstream.observe import simulated_view
from hushstream.server import REQUEST_SIZE, create_app, make_server, running
from hushstream.shaper import PROFILES as REAL_PROFILES
from hushstream.shaper import Profile
from hushstream.tap import RecordParser, Tap

# The same code path with a faster clock, so that the suite stays quick.
FAST = dataclasses.replace(REAL_PROFILES["hush"], interval_ms=5)
PROFILES = REAL_PROFILES | {"hush": FAST}


def documents_for(state, profile):
    audit = {
        "max_budget": 0.1,
        "profiles": [{"fingerprint": profile.fingerprint, "leakage_upper": 0.0}],
    }
    body = policy.make_policy(profile, audit, version=1, budget=0.05)
    return {
        "policy": policy.sign("policy", body, pki.signing_key(state, "operator")),
        "audit": policy.sign("audit", audit, pki.signing_key(state, "auditor")),
    }


@contextlib.asynccontextmanager
async def service(state, tokens, limiter, answers, profile, *, promise=None):
    """Yields (tap url, direct port, observations)."""
    seen = []
    documents = documents_for(state, promise or profile)
    app = create_app(profile, ReplayBackend(answers), tokens, documents, limiter)
    async with running(make_server(app, state)) as port:
        tap = Tap(("127.0.0.1", port), on_close=lambda _, o: seen.append(o))
        tap_port = await tap.start()
        try:
            yield f"https://localhost:{tap_port}", port, seen
        finally:
            await tap.stop()


def client(state, url, token, **options):
    key = pki.verify_key(state, "operator")
    return HushClient(url, token, state / "ca.crt.pem", key, **options)


async def ask(c, prompt):
    return "".join([t async for t in c.chat(prompt)])


async def settled(seen, count):
    async with asyncio.timeout(5):
        while len(seen) < count:
            await asyncio.sleep(0.01)


@pytest.mark.parametrize("name", PROFILES)
def test_answers_survive_every_profile(name, state, tokens, no_limit, answers):
    async def go():
        token = tokens.issue("t")
        async with service(state, tokens, no_limit, answers, PROFILES[name]) as (url, _, _):
            async with client(state, url, token) as c:
                got = await asyncio.gather(*(ask(c, a.prompt) for a in answers))
                assert got == [a.text for a in answers]

    asyncio.run(go())


@pytest.mark.parametrize("name", ["open", "batch", "bucket", "uniform", "hush"])
def test_wire_sizes_equal_the_simulation(name, state, tokens, no_limit, answers):
    """The audit simulates; this proves that the simulation predicts real TLS records.

    The fixed rate must stay well above the timer resolution (about 15 ms on Windows).
    """
    profile = dataclasses.replace(FAST, interval_ms=40) if name == "hush" else PROFILES[name]

    async def go():
        token = tokens.issue("t")

        async def one(url, answer):
            async with client(state, url, token, require_policy=False) as c:
                await ask(c, answer.prompt)

        async with service(state, tokens, no_limit, answers, profile) as (url, _, seen):
            await asyncio.gather(*(one(url, a) for a in answers))
            await settled(seen, len(answers))
        return [[size for _, size in o.response()][1:-1] for o in seen]

    expected = [simulated_view(a, profile).sizes.tolist() for a in answers]
    assert sorted(asyncio.run(go())) == sorted(expected)


def test_requests_have_one_size_on_the_wire(state, tokens, no_limit, answers):
    async def go():
        token = tokens.issue("t")
        async with service(state, tokens, no_limit, answers, PROFILES["open"]) as (url, _, seen):
            for prompt in (answers[0].prompt, "x" * 3000):
                async with client(state, url, token, require_policy=False) as c:
                    await ask(c, prompt)
            await settled(seen, 2)
        return [[r.length for r in o.records if not r.from_server] for o in seen]

    first, second = asyncio.run(go())
    assert first == second
    assert len(pad_request("é" * 50)) == len(pad_request("hi")) == REQUEST_SIZE
    with pytest.raises(ValueError):
        pad_request("x" * REQUEST_SIZE)


def test_access_control(state, tokens, answers):
    async def go():
        user, auditor = tokens.issue("u"), tokens.issue("a", "auditor")
        limiter = RateLimiter(per_minute=1, burst=4)
        async with service(state, tokens, limiter, answers, PROFILES["open"]) as (_, port, _):
            verify = pki.client_context(state / "ca.crt.pem")
            async with httpx.AsyncClient(
                base_url=f"https://localhost:{port}", verify=verify
            ) as http:

                async def status(path, token, **kw):
                    headers = {"Authorization": f"Bearer {token}"} if token else {}
                    method = "POST" if "content" in kw else "GET"
                    return (await http.request(method, path, headers=headers, **kw)).status_code

                assert await status("/v1/policy", None) == 401
                assert await status("/v1/policy", "hs_bad") == 401
                assert await status("/v1/audit", user) == 403
                assert await status("/v1/audit", auditor) == 200
                assert await status("/v1/chat", user, content=b"{}") == 400
                assert await status("/v1/chat", user, content=b"[" * REQUEST_SIZE) == 400
                assert await status("/v1/policy", user) == 200
                assert await status("/v1/policy", user) == 429
                assert await status("/docs", user) == 404

    asyncio.run(go())


def test_tls_refuses_old_versions_and_unknown_authorities(state, tokens, no_limit, answers):
    async def go():
        async with service(state, tokens, no_limit, answers, PROFILES["open"]) as (_, port, _):
            old = pki.client_context(state / "ca.crt.pem")
            old.minimum_version = ssl.TLSVersion.TLSv1_2
            old.maximum_version = ssl.TLSVersion.TLSv1_2
            with pytest.raises((ssl.SSLError, ConnectionError)):
                await asyncio.open_connection("localhost", port, ssl=old)
            with pytest.raises(ssl.SSLCertVerificationError):
                await asyncio.open_connection("localhost", port, ssl=ssl.create_default_context())
            with pytest.raises(ssl.SSLCertVerificationError):
                context = pki.client_context(state / "ca.crt.pem")
                await asyncio.open_connection(
                    "127.0.0.1", port, ssl=context, server_hostname="example.com"
                )

    asyncio.run(go())


def test_client_detects_a_server_that_drops_the_defence(state, tokens, no_limit, answers):
    """The policy promises fixed-size frames, the server sends natural ones."""

    async def go():
        token = tokens.issue("t")
        running_service = service(
            state, tokens, no_limit, answers, PROFILES["open"], promise=PROFILES["uniform"]
        )
        async with running_service as (url, _, _), client(state, url, token) as c:
            with pytest.raises(ConformanceError):
                await ask(c, answers[2].prompt)

    asyncio.run(go())


def test_client_rejects_a_policy_from_another_operator(
    state, tokens, no_limit, answers, tmp_path_factory
):
    other = tmp_path_factory.mktemp("other")
    pki.create(other)

    async def go():
        async with service(state, tokens, no_limit, answers, PROFILES["open"]) as (url, _, _):
            c = HushClient(
                url, tokens.issue("t"), state / "ca.crt.pem", pki.verify_key(other, "operator")
            )
            async with c:
                with pytest.raises(policy.PolicyError):
                    await ask(c, answers[0].prompt)

    asyncio.run(go())


def test_tampering_on_the_path_is_detected(state, tokens, no_limit, answers):
    """An active attacker flips one ciphertext bit; TLS must abort instead of delivering it."""

    class FlippingTap(Tap):
        async def _relay(self, reader, writer, observation, number, *, from_server):
            parser = RecordParser()
            with contextlib.suppress(ConnectionError):
                while data := await reader.read(65536):
                    parser.feed(data)
                    observation.records.extend([None] * len(data))
                    if from_server and len(observation.records) > 7000:
                        data = data[:-1] + bytes([data[-1] ^ 1])
                    writer.write(data)
                    await writer.drain()
            writer.close()

    async def go():
        token = tokens.issue("t")
        async with service(state, tokens, no_limit, answers, PROFILES["open"]) as (_, port, _):
            tap = FlippingTap(("127.0.0.1", port))
            url = f"https://localhost:{await tap.start()}"
            async with client(state, url, token, require_policy=False) as c:
                with pytest.raises((httpx.TransportError, ssl.SSLError, FrameError)):
                    await ask(c, answers[3].prompt)
            await tap.stop()

    asyncio.run(go())


def test_unknown_prompt_fails_visibly_not_silently(state, tokens, no_limit, answers):
    async def go():
        token = tokens.issue("t")
        for name in ("open", "hush"):
            async with service(state, tokens, no_limit, answers, PROFILES[name]) as (url, _, _):
                async with client(state, url, token) as c:
                    assert await ask(c, "never recorded") == "[the model is unavailable]"

    asyncio.run(go())


def test_shape_check():
    check_shape(Profile("p", frame_size=32, length_step=2), [32, 32])
    for sizes in ([32], [32, 33]):
        with pytest.raises(ConformanceError):
            check_shape(Profile("p", frame_size=32, length_step=2), sizes)
    with pytest.raises(ConformanceError):
        check_shape(Profile("p", bucket=16), [16, 20])


def test_record_parser_handles_split_headers():
    data = b"\x17\x03\x03\x00\x03abc" * 3
    for step in (1, 4, 6, 24):
        parser = RecordParser()
        found = [r for i in range(0, 24, step) for r in parser.feed(data[i : i + step])]
        assert found == [(23, 3)] * 3
    with pytest.raises(ValueError):
        RecordParser().feed(b"GET / HTTP/1.1")
