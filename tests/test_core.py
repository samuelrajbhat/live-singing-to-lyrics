"""Synthetic fixtures exercise contracts only. They are never study observations."""

import numpy as np
import pytest

from src.audio import load_audio, microphone, noisy, save_audio
from src.demo import render
from src.io_utils import digest, read_json
from src.matching import Index, accept, normalize, tune
from src.transcribe import validate, word_errors
from src.web_search import resolve


@pytest.fixture
def index():
    return Index(
        {
            "a": {"lyrics": "wind in a bottle near a tall tree", "title": "A"},
            "b": {"lyrics": "wind in a bottle far away", "title": "B"},
            "c": {"lyrics": "no words are lost", "title": "C"},
        },
        read_json("experiments/study.json")["retrieval"],
    )


def test_normalization():
    assert normalize("  IT’S... a   co-op's! ") == "its a co ops"
    assert normalize("http_24") == "http 24"
    assert normalize("?!") == ""


def test_exact_boundaries_and_ties(index):
    assert index.exact("wind in a bottle") == ["a", "b"]
    assert index.exact("ind in a") == []
    assert index.exact("near a tall tree") == ["a"]


@pytest.mark.parametrize("text", ["", "um", "I see"])
def test_low_information(index, text):
    assert not index.exact(text)
    assert not index.fuzzy(text)
    assert not accept([], 0)


def test_fuzzy_offsets_and_order(index):
    pool = index.fuzzy("near a tal tree")
    assert pool[0]["song_id"] == "a" and pool[0]["offset"] == 4
    assert pool[0]["passage"] == "near a tall tree"
    assert accept(pool, 90) == ["a", pool[1]["song_id"], pool[2]["song_id"]]
    assert not accept(pool, 100)
    assert [x["song_id"] for x in index.fuzzy("wind in a bottle")][:2] == ["a", "b"]


def test_threshold_tie():
    pool = [dict(song_id="a", score=85)]
    dev = [dict(pool=pool, song_id="a", known=True), dict(pool=[], known=False)]
    assert tune(dev, [60, 85, 90])[0] == 85
    with pytest.raises(ValueError):
        tune(dev[:1], [60])


def test_wer():
    assert word_errors("ONE two", "one too")["S"] == 1
    assert word_errors("one two", "")["D"] == 2
    assert word_errors("one", "one two three four")["wer"] == 3
    with pytest.raises(ValueError):
        word_errors("", "no")


def test_noise():
    audio = np.linspace(-0.1, 0.1, 16000, dtype=np.float32)
    mix, scale = noisy(audio, 5, 42)
    assert np.array_equal(mix, noisy(audio, 5, 42)[0])
    assert 10 * np.log10(
        np.mean(audio**2) / np.mean((scale * mix - audio) ** 2)
    ) == pytest.approx(5, abs=0.0001)
    with pytest.raises(ValueError):
        noisy(audio * 0, 5, 0)


def test_recorded_window_io(tmp_path):
    path = tmp_path / "unit.wav"
    save_audio(path, np.zeros(1600, dtype=np.float32))
    assert len(load_audio(path)) == 1600
    with pytest.raises(FileExistsError):
        save_audio(path, np.zeros(1600))
    with pytest.raises(ValueError):
        microphone(-1)


def test_leakage(tmp_path):
    p = tmp_path / "unit"
    p.write_bytes(b"x")
    x = dict(clip="one", known="1", song_id="a", path=p, sha256=digest(p), split="dev")
    validate([x], {"a": {}})
    for row in [
        x,
        {**x, "clip": "two", "split": "test"},
        {**x, "clip": "two", "known": "0"},
        {**x, "clip": "two", "sha256": "mismatch"},
    ]:
        with pytest.raises(ValueError):
            validate([x, row], {"a": {}})


def test_titles_and_display(index):
    assert resolve(
        [{"title": "Bingo (folk song)"}, {"title": "Bingo"}], {"en004": "Bingo"}
    ) == ["en004"]
    assert resolve([{"title": "Bingo"}], {"z": "Bin"}) == []
    assert "bottle" in render(["a"], index.catalog)
    assert "No confident" in render([], index.catalog)
