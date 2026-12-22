"""Command line entry point."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from . import corpus

PROMPTS = Path("data/prompts.jsonl")
RAW_ANSWERS = Path("data/raw/answers.jsonl")
ANSWERS = Path("data/answers.jsonl.gz")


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
    answers = corpus.load_answers(RAW_ANSWERS)
    if len(answers) == len(corpus.load_prompts(PROMPTS)):
        corpus.save(ANSWERS, sorted(answers, key=lambda a: a.id))
        print(f"{len(answers)} answers -> {ANSWERS}")


def parser() -> argparse.ArgumentParser:
    from .collect import MODEL_FILE

    root = argparse.ArgumentParser(prog="hushstream", description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)

    def add(name, function, text):
        sub = commands.add_parser(name, help=text)
        sub.set_defaults(run=function)
        return sub

    p = add("prompts", cmd_prompts, "select labelled questions from MMLU")
    p.add_argument("--per-topic", type=int, default=200)
    p = add("generate", cmd_generate, "record the local model answering every prompt")
    p.add_argument("--llama", type=Path, default=Path("tools/llama/llama-server.exe"))
    p.add_argument("--model", type=Path, default=Path("models") / MODEL_FILE)
    p.add_argument("--slots", type=int, default=4)
    p.add_argument("--limit", type=int)
    return root


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        args.run(args)
    except (RuntimeError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
