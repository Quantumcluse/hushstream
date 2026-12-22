import random

import pytest

from hushstream.framing import DONE, END, MAX_FRAME, Frame, FrameDecoder, FrameError
from hushstream.shaper import PROFILES, Profile, Shaper, simulate


def run(profile, answer, seed=0):
    chunks = [c.encode() for c in answer.chunks]
    return simulate(profile, chunks, answer.times, answer.end, random.Random(seed))


def test_decoder_handles_any_split():
    frames = [Frame(b"hello", 3), Frame(b"", 9), Frame("é".encode(), 0, DONE | END)]
    data = b"".join(f.encode() for f in frames)
    for step in (1, 2, 7, len(data)):
        decoder = FrameDecoder()
        out = [f for i in range(0, len(data), step) for f in decoder.feed(data[i : i + step])]
        decoder.close()
        assert out == frames


def test_decoder_rejects_truncation_and_trailing_data():
    decoder = FrameDecoder()
    list(decoder.feed(Frame(b"x").encode()))
    with pytest.raises(FrameError):
        decoder.close()
    with pytest.raises(FrameError):
        list(FrameDecoder().feed(Frame(b"x", 0, END).encode() + b"!"))
    with pytest.raises(FrameError):
        list(FrameDecoder().feed(b"\xff\x00\x00\x00\x00"))
    with pytest.raises(FrameError):
        Frame(b"x" * MAX_FRAME).encode()


@pytest.mark.parametrize("name", PROFILES)
def test_every_profile_delivers_the_exact_answer(name, answers):
    for answer in answers:
        frames = [f for _, f in run(PROFILES[name], answer)]
        assert b"".join(f.content for f in frames).decode() == answer.text
        assert [bool(f.flags & END) for f in frames] == [False] * (len(frames) - 1) + [True]
        assert sum(bool(f.flags & DONE) for f in frames) == 1


@pytest.mark.parametrize("name", PROFILES)
def test_an_empty_answer_still_ends(name):
    frames = simulate(PROFILES[name], [], [], 0.01, random.Random(0))
    assert frames[-1][1].flags & END


def test_uniform_hides_sizes_and_rounds_the_count(answers):
    for answer in answers:
        frames = [f for _, f in run(PROFILES["uniform"], answer)]
        assert {f.size for f in frames} == {32}
        assert len(frames) % 64 == 0


def test_hush_output_depends_only_on_the_length_class():
    """Different texts, sizes and token timing must look identical on the wire."""
    from conftest import make_answer

    def view(answer):
        return [(round(t, 9), f.size) for t, f in run(PROFILES["hush"], answer)]

    a = make_answer("a", ["i"] * 12, step=0.001)
    b = make_answer("b", [" constitutionally"] * 30, step=0.03)
    assert view(a) == view(b)
    assert len(view(a)) == 64


def test_long_tokens_are_split_not_leaked():
    profile = Profile("p", frame_size=16)
    shaper = Shaper(profile)
    frames = shaper.push(b"x" * 100) + shaper.finish()
    assert {f.size for f in frames} == {16}
    assert b"".join(f.content for f in frames) == b"x" * 100


@pytest.mark.parametrize(
    "bad",
    [
        {"batch_tokens": 0},
        {"random_pad": -1},
        {"frame_size": 5},
        {"interval_ms": 50},
        {"frame_size": 32, "bucket": 16},
        {"bucket": 9000},
        {"bucket": 1.5},
    ],
)
def test_invalid_profiles_are_rejected(bad):
    with pytest.raises(ValueError):
        Profile("bad", **bad)


def test_fingerprint_follows_parameters_not_names():
    assert Profile("a", bucket=16).fingerprint == Profile("b", bucket=16).fingerprint
    assert Profile("a", bucket=16).fingerprint != Profile("a", bucket=32).fingerprint
