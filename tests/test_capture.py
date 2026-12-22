"""Real TLS recordings must be comparable with the simulation that the audit uses."""

import asyncio

import numpy as np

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


def test_evaluation_reports_frame_differences(answers):
    class Guess:
        def scores(self, views):
            return np.eye(2)[[0, 1]]

    chosen, y = answers[:2], np.array([0, 1])
    views = [capture.simulated_view(a, PROFILES["hush"]) for a in chosen]
    shorter = capture.View(views[1].sizes[:-3], views[1].times[:-3])
    result = capture.evaluate([views[0], shorter], chosen, y, PROFILES["hush"], Guess())
    assert result["frame_difference"] == [-3]
    assert result["identical_count"] == 0.5
    assert result["live"]["accuracy"] == 1
