"""Real TLS recordings must be comparable with the simulation that the audit uses."""

import asyncio

from hushstream import capture
from hushstream.shaper import PROFILES


def test_live_capture_matches_the_simulation(tmp_path, answers):
    chosen = answers[:3]
    seen = asyncio.run(capture.capture(chosen, PROFILES["open"], parallel=3))
    capture.save(tmp_path / "live" / "open.json", seen)
    live = capture.load(tmp_path / "live" / "open.json", chosen)
    result = capture.agreement(live, chosen, PROFILES["open"])
    assert result["answers"] == 3
    assert result["identical_sizes"] == result["identical_count"] == 1
    assert result["mean_time_error_ms"] < 250


def test_agreement_notices_a_different_profile(answers):
    chosen = answers[:2]
    seen = asyncio.run(capture.capture(chosen, PROFILES["bucket"], parallel=2))
    views = [capture.captured_view(seen[a.id]) for a in chosen]
    result = capture.agreement(views, chosen, PROFILES["open"])
    assert result["identical_sizes"] == 0
    assert result["mean_time_error_ms"] is None
