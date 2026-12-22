"""Command line entry point."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import sys
from pathlib import Path

from . import corpus

PROMPTS = Path("data/prompts.jsonl")
RAW_ANSWERS = Path("data/raw/answers.jsonl")
ANSWERS = Path("data/answers.jsonl.gz")
FRESH = Path("data/fresh.jsonl.gz")
RUNS = Path("runs/cells")
DETECTORS = Path("detectors")


def cmd_prompts(args) -> None:
    from .collect import build_prompts

    prompts = build_prompts(Path("data/raw"), args.per_topic)
    corpus.save(PROMPTS, prompts)
    for topic, splits in corpus.summary(prompts).items():
        print(f"{topic:12s} {splits}")
    print(f"{len(prompts)} prompts -> {PROMPTS}")


def cmd_generate(args) -> None:
    from .collect import generate, llama_server

    prompts = corpus.load_prompts(PROMPTS)[: args.limit]
    with llama_server(args.llama, args.model, args.slots) as url:
        asyncio.run(generate(url, prompts, RAW_ANSWERS, args.slots))
    cmd_pack(args)


def cmd_pack(args) -> None:
    """Publish what has been recorded. Prompts are answered in random order, so any prefix is a
    fair sample of all topics. A published corpus is never changed: later answers become a second
    file, which serves as a test set that no model or decision has seen."""
    answers, path = corpus.load_answers(RAW_ANSWERS), ANSWERS
    if ANSWERS.exists():
        known = {a.id for a in corpus.load_answers(ANSWERS)}
        answers, path = [a for a in answers if a.id not in known], FRESH
    if not answers:
        print("nothing new to publish")
        return
    corpus.save(path, sorted(answers, key=lambda a: a.id))
    for topic, splits in corpus.summary(answers).items():
        print(f"{topic:12s} {splits}")
    print(f"{len(answers)} answers -> {path}")


def cmd_keygen(args) -> None:
    from . import pki

    pki.create(args.state)
    print(f"keys and certificates -> {args.state}")
    if not os.environ.get(pki.PASSPHRASE_ENV):
        print(f"note: signing keys are not encrypted; set {pki.PASSPHRASE_ENV} to encrypt them")


def cmd_token(args) -> None:
    from .auth import TokenStore

    store = TokenStore(args.state / "tokens.json")
    if args.revoke:
        print("revoked" if store.revoke(args.revoke) else "no such token")
    else:
        print(store.issue(args.name, args.role, args.days))


def cmd_experiment(args) -> None:
    from .experiments import run

    run(args.groups, ANSWERS, RUNS, args.workers)


def cmd_capture(args) -> None:
    """Record held-out answers over real TLS and let the trained eavesdropper guess."""
    from . import capture
    from .auditor import SequenceCNN
    from .dashboard import held_out
    from .shaper import PROFILES

    test, y = held_out(corpus.load_answers(ANSWERS))
    test, y = test[: args.limit], y[: args.limit]
    report = json.loads(args.out.read_text("utf-8")) if args.out.exists() else {}
    for name in args.profiles:
        path = Path("runs/live") / f"{name}.json"
        capture.save(path, asyncio.run(capture.capture(test, PROFILES[name], args.parallel)))
        detector = SequenceCNN.load(DETECTORS / f"{name}.safetensors")
        report[name] = capture.evaluate(capture.load(path, test), test, y, PROFILES[name], detector)
        print(name, json.dumps(report[name]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    _write_json(args.out, report)


def cmd_detectors(args) -> None:
    from .report import train_detector
    from .shaper import PROFILES

    answers = corpus.load_answers(ANSWERS)
    for name in ("open", args.profile):
        path = DETECTORS / f"{name}.safetensors"
        accuracy = train_detector(answers, PROFILES[name], path)
        print(f"{name}: held-out balanced accuracy {accuracy:.3f} -> {path}")


def cmd_audit(args) -> None:
    """Auditor: sign the measured leakage of every profile."""
    from . import policy
    from .experiments import run
    from .report import audit_body

    results = run(["main"], ANSWERS, RUNS, args.workers)
    body = audit_body(results, corpus.load_answers(ANSWERS), DETECTORS, args.max_budget)
    _write_json(args.state / "audit.json", policy.sign("audit", body, _key(args, "auditor")))
    for row in sorted(body["profiles"], key=lambda r: -r["leakage_upper"]):
        print(f"{row['name']:8s} leakage {row['leakage']:.3f} (upper {row['leakage_upper']:.3f})")


def cmd_approve(args) -> None:
    """Operator: choose a profile. Refuses one that the server would reject."""
    from . import pki, policy
    from .shaper import PROFILES

    if not (args.state / "audit.json").exists():
        raise policy.PolicyError("missing audit.json; run audit first")
    audit = json.loads((args.state / "audit.json").read_text("utf-8"))
    path, store = args.state / "policy.json", policy.VersionStore(args.state / "policy.version")
    last = json.loads(path.read_text("utf-8"))["body"]["version"] if path.exists() else 0
    body = policy.make_policy(
        PROFILES[args.profile],
        audit["body"],
        version=max(last, store.read()) + 1,
        budget=args.budget,
        days=args.days,
    )
    document = policy.sign("policy", body, _key(args, "operator"))
    operator, auditor = (pki.verify_key(args.state, role) for role in pki.ROLES)
    approved = policy.authorise(document, audit, operator, auditor)
    _write_json(path, document)
    print(f"policy {approved.version}: {approved.profile.name}, leakage {approved.leakage:.3f}")


def cmd_report(args) -> None:
    from .experiments import GROUPS, run
    from .figures import build

    results = {g: run([g], ANSWERS, RUNS, args.workers) for g in GROUPS}
    build(results, corpus.load_answers(ANSWERS), Path("results"))
    print("figures and tables -> results/")


def _authorise(state: Path):
    from . import pki, policy
    from .report import load_documents

    documents, store = load_documents(state), policy.VersionStore(state / "policy.version")
    operator, auditor = (pki.verify_key(state, role) for role in pki.ROLES)
    approved = policy.authorise(
        documents["policy"], documents["audit"], operator, auditor, seen_version=store.read()
    )
    store.advance(approved.version)
    return approved, documents


@contextlib.contextmanager
def _backend(args):
    from .backend import LlamaBackend, ReplayBackend
    from .collect import llama_server

    if args.replay:
        yield ReplayBackend(corpus.load_answers(ANSWERS))
    else:
        with llama_server(args.llama, args.model, slots=2) as url:
            yield LlamaBackend(url)


def cmd_serve(args) -> None:
    from .auth import TokenStore
    from .server import create_app, make_server

    approved, documents = _authorise(args.state)
    print(
        f"policy {approved.version}: profile {approved.profile.name}, audited leakage "
        f"{approved.leakage:.3f} within budget {approved.budget:.3f}"
    )
    with _backend(args) as backend:
        tokens = TokenStore(args.state / "tokens.json")
        app = create_app(approved.profile, backend, tokens, documents)
        print(f"https://localhost:{args.port}", flush=True)
        make_server(app, args.state, port=args.port).run()


def cmd_chat(args) -> None:
    from . import pki
    from .client import HushClient

    token = os.environ.get("HUSHSTREAM_TOKEN")
    if not token:
        raise ValueError("set HUSHSTREAM_TOKEN to a token from 'hushstream token'")

    async def go() -> None:
        key = pki.verify_key(args.state, "operator")
        async with HushClient(args.url, token, args.state / "ca.crt.pem", key) as client:
            async for text in client.chat(args.prompt):
                print(text, end="", flush=True)
        print()

    asyncio.run(go())


def cmd_demo(args) -> None:
    from .dashboard import demo, pick_examples
    from .report import load_detector

    approved, documents = _authorise(args.state)
    trusted = documents["audit"]["body"]["detectors"]
    names = {"plain": "open", "hush": approved.profile.name}
    detectors = {k: load_detector(DETECTORS, v, trusted) for k, v in names.items()}
    examples = pick_examples(corpus.load_answers(ANSWERS))

    async def go(backend) -> None:
        running = demo(
            args.state, backend, detectors, examples, documents, approved.profile, args.port
        )
        async with running as url:
            print(f"open {url}  (Ctrl+C stops it)", flush=True)
            await asyncio.Event().wait()

    with _backend(args) as backend, contextlib.suppress(KeyboardInterrupt):
        asyncio.run(go(backend))


def _key(args, role: str):
    from . import pki

    return pki.signing_key(args.state, role)


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", "utf-8", newline="\n")


def parser() -> argparse.ArgumentParser:
    from .auth import ROLES
    from .collect import MODEL_FILE
    from .experiments import GROUPS
    from .report import DEFAULT_BUDGET
    from .shaper import DEFAULT_PROFILE, PROFILES

    root = argparse.ArgumentParser(prog="hushstream", description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)

    def add(name, function, text):
        sub = commands.add_parser(name, help=text)
        sub.set_defaults(run=function)
        return sub

    def stateful(name, function, text):
        sub = add(name, function, text)
        sub.add_argument("--state", type=Path, default=Path("state"), help="key store folder")
        return sub

    def model_options(sub):
        binary = "llama-server.exe" if os.name == "nt" else "llama-server"
        sub.add_argument("--llama", type=Path, default=Path("tools/llama") / binary)
        sub.add_argument("--model", type=Path, default=Path("models") / MODEL_FILE)

    p = add("prompts", cmd_prompts, "select labelled questions from MMLU")
    p.add_argument("--per-topic", type=int, default=200)
    p = add("generate", cmd_generate, "record the local model answering every prompt")
    model_options(p)
    p.add_argument("--slots", type=int, default=4)
    p.add_argument("--limit", type=int)
    add("pack", cmd_pack, "compress the answers recorded so far into the corpus file")
    p = add("experiment", cmd_experiment, "run cached experiment cells")
    p.add_argument("groups", nargs="+", choices=GROUPS)
    p.add_argument("--workers", type=int, default=4)
    p = add("report", cmd_report, "draw figures and tables from all experiments")
    p.add_argument("--workers", type=int, default=4)
    p = add("capture", cmd_capture, "record and attack held-out answers over real TLS")
    p.add_argument("profiles", nargs="+", choices=("open", DEFAULT_PROFILE))
    p.add_argument("--out", type=Path, default=Path("results/live.json"))
    p.add_argument("--parallel", type=int, default=32)
    p.add_argument("--limit", type=int)
    p = add("detectors", cmd_detectors, "train the eavesdroppers used by the demo")
    p.add_argument("--profile", choices=PROFILES, default=DEFAULT_PROFILE)

    p = stateful("keygen", cmd_keygen, "create the CA, certificates and signing keys")
    p = stateful("token", cmd_token, "issue or revoke an access token")
    p.add_argument("--name", default="user")
    p.add_argument("--role", choices=ROLES, default="user")
    p.add_argument("--days", type=float, default=30)
    p.add_argument("--revoke", metavar="TOKEN_ID")
    p = stateful("audit", cmd_audit, "measure leakage and sign the report (auditor)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-budget", type=float, default=DEFAULT_BUDGET)
    p = stateful("approve", cmd_approve, "sign the traffic policy (operator)")
    p.add_argument("--profile", choices=PROFILES, default=DEFAULT_PROFILE)
    p.add_argument("--budget", type=float, default=DEFAULT_BUDGET)
    p.add_argument("--days", type=float, default=30)
    for name, function, port, text in (
        ("serve", cmd_serve, 8443, "run the protected chat service"),
        ("demo", cmd_demo, 8765, "compare plain TLS and Hushstream side by side"),
    ):
        p = stateful(name, function, text)
        p.add_argument("--port", type=int, default=port)
        p.add_argument("--replay", action="store_true", help="use recorded answers, no model")
        model_options(p)
    p = stateful("chat", cmd_chat, "ask one question")
    p.add_argument("prompt")
    p.add_argument("--url", default="https://localhost:8443")
    return root


def main(argv: list[str] | None = None) -> int:
    import httpx

    args = parser().parse_args(argv)
    try:
        args.run(args)
    except httpx.HTTPStatusError as exc:
        code = exc.response.status_code
        reason = {401: "the token is not valid", 429: "too many requests"}.get(code, "refused")
        print(f"error: {reason} (HTTP {code})", file=sys.stderr)
        return 1
    except (RuntimeError, ValueError, OSError, httpx.TransportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
