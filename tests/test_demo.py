"""The demo page end to end, with a stand-in for the trained eavesdropper."""

import asyncio
import json

import httpx
import numpy as np
import pytest
from test_service import FAST, documents_for

from hushstream.backend import ReplayBackend
from hushstream.dashboard import demo
from hushstream.experiments import CLASSES


class StubDetector:
    def __init__(self):
        self.views = []

    def scores(self, views):
        self.views += views
        return np.full((len(views), len(CLASSES)), 1 / len(CLASSES))


def test_demo_streams_both_sides(state, answers):
    detectors = {"plain": StubDetector(), "hush": StubDetector()}
    answer = answers[2]

    async def go():
        documents = documents_for(state, FAST)
        running = demo(state, ReplayBackend(answers), detectors, answers, documents, FAST, port=0)
        async with running as url, httpx.AsyncClient(base_url=url, timeout=30) as http:
            page = await http.get("/")
            assert "Hushstream" in page.text
            assert "script-src 'self'" in page.headers["content-security-policy"]
            assert (await http.get("/app.js")).status_code == 200
            assert (await http.get("/server.key")).status_code == 404
            assert (await http.get("/", headers={"Host": "evil.example"})).status_code == 400
            assert (await http.get("/api/examples")).json()["topics"] == list(CLASSES)
            response = await http.post("/api/ask", json={"prompt": answer.prompt})
            return [json.loads(line) for line in response.text.splitlines()]

    events = asyncio.run(go())
    for side in ("plain", "hush"):
        own = [e for e in events if e["side"] == side]
        assert "".join(e["text"] for e in own if e["type"] == "text") == answer.text
        assert sum(e["type"] == "guess" for e in own) == 1
        assert not [e for e in own if e["type"] == "error"]
    assert len(set(detectors["hush"].views[0].sizes)) == 1
    assert len(set(detectors["plain"].views[0].sizes)) > 1


@pytest.fixture(autouse=True)
def _clean(state):
    yield
    (state / "demo-tokens.json").unlink(missing_ok=True)
