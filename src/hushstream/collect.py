"""Build the prompt set and record a local model answering it, token by token."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import random
import subprocess  # nosec B404 - runs the pinned local model server
import time
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path

import httpx

from .backend import LlamaBackend
from .corpus import MMLU_FILES, Answer, Prompt, select_prompts

MODEL_FILE = "qwen2.5-0.5b-instruct-q4_k_m.gguf"
MODEL_SHA256 = "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"
MODEL_URL = (
    "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/"
    f"9217f5db79a29953eb74d5343926648285ec7e67/{MODEL_FILE}"
)


def build_prompts(raw: Path, per_topic: int) -> list[Prompt]:
    """Download MMLU at a pinned revision and select open questions."""
    import pandas as pd

    raw.mkdir(parents=True, exist_ok=True)
    rows: list[tuple[str, str]] = []
    for url in MMLU_FILES:
        path = raw / url.rsplit("/", 1)[1]
        if not path.exists():
            response = httpx.get(url, follow_redirects=True, timeout=120)
            response.raise_for_status()
            path.write_bytes(response.content)
        frame = pd.read_parquet(path, columns=["question", "subject"])
        rows += frame.itertuples(index=False, name=None)
    return select_prompts(rows, per_topic)


def verify_model(path: Path) -> None:
    """Refuse to load a model file that is not the pinned one."""
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; download it from {MODEL_URL}")
    with path.open("rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    if actual != MODEL_SHA256:
        raise ValueError(f"{path.name} does not match its pinned SHA-256")


@contextlib.contextmanager
def llama_server(binary: Path, model: Path, slots: int = 4, port: int = 8099) -> Iterator[str]:
    """Run llama-server on the loopback interface only."""
    verify_model(model)
    command = [
        str(binary), "--model", str(model), "--host", "127.0.0.1", "--port", str(port),
        "--parallel", str(slots), "--ctx-size", str(1024 * slots), "--threads", "4",
    ]  # fmt: skip
    url = f"http://127.0.0.1:{port}"
    with contextlib.suppress(httpx.HTTPError):
        httpx.get(f"{url}/health", timeout=1)
        raise RuntimeError(f"port {port} is already in use")
    quiet = subprocess.DEVNULL
    process = subprocess.Popen(command, stdout=quiet, stderr=quiet)  # noqa: S603
    try:
        for _ in range(240):
            if process.poll() is not None:
                raise RuntimeError("llama-server stopped during startup")
            with contextlib.suppress(httpx.HTTPError):
                if httpx.get(f"{url}/health", timeout=1).status_code == 200:
                    break
            time.sleep(0.25)
        else:
            raise RuntimeError("llama-server did not become ready")
        yield url
    finally:
        process.terminate()
        process.wait(10)


async def record(backend: LlamaBackend, prompt: Prompt) -> Answer:
    start, chunks, times, stop = time.perf_counter(), [], [], ""
    async for text, reason in backend.events(prompt.text, seed=int(prompt.id[:8], 16)):
        if text:
            chunks.append(text)
            times.append(round(time.perf_counter() - start, 4))
        stop = reason or stop
    end = round(time.perf_counter() - start, 4)
    return Answer(prompt.id, prompt.topic, prompt.split, prompt.text, chunks, times, end, stop)


async def generate(url: str, prompts: list[Prompt], out: Path, slots: int = 4) -> None:
    """Append answers to ``out``. A rerun continues where the last one stopped."""
    done = set()
    if out.exists():
        done = {json.loads(line)["id"] for line in out.read_text("utf-8").splitlines()}
    todo = [p for p in prompts if p.id not in done]
    # Random order: slowdowns of this machine must not line up with a topic.
    random.Random(11).shuffle(todo)  # noqa: S311
    backend, queue, started = LlamaBackend(url), iter(todo), time.perf_counter()
    out.parent.mkdir(parents=True, exist_ok=True)
    finished = 0
    with out.open("a", encoding="utf-8", newline="\n") as handle:

        async def worker() -> None:
            nonlocal finished
            for prompt in queue:
                answer = await record(backend, prompt)
                handle.write(json.dumps(asdict(answer), ensure_ascii=False) + "\n")
                handle.flush()
                finished += 1
                if finished % 50 == 0:
                    minutes = (time.perf_counter() - started) / 60
                    print(f"{finished}/{len(todo)} answers, {minutes:.1f} min", flush=True)

        await asyncio.gather(*(worker() for _ in range(slots)))
    await backend.close()
