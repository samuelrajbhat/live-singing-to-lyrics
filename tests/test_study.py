"""Sanity checks for the actual manifest, paired runs and aggregate definitions."""

from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from src.evaluate import make_record, paired
from src.io_utils import read_csv, read_json, read_log
from src.local_lm import probabilities
from src.matching import Index, accept
from src.statistics import bootstrap, compare, summarize
from src.transcribe import word_errors


def test_bootstrap():
    assert bootstrap([("a", 1)] * 6 + [("b", 1)] * 6, 55, 100) == (1, 1)
    a = [dict(song_id="a", clip="c", top1=1), dict(song_id="b", clip="d", top1=None)]
    b = [dict(song_id="a", clip="c", top1=0), dict(song_id="b", clip="d", top1=1)]
    assert compare(a, b, 22, 100)["difference"] == -1


def test_two_logits():
    values = np.array([[[5000.0, 5000.0, 0.0]], [[-5000.0, 5000.0, 10000.0]]])
    assert list(probabilities(values, 0, 1)) == [50.0, 0.0]


@pytest.mark.skipif(not Path("data/manifest.csv").exists(), reason="prepare CSD first")
def test_manifest():
    rows = read_csv("data/manifest.csv")
    cat = read_json("data/catalog.json")
    assert len(cat) == 30
    assert len(rows) == 198 == len({r["clip"] for r in rows})
    assert len({r["sha256"] for r in rows}) == 198
    assert Counter((r["split"], r["known"]) for r in rows) == {
        ("dev", "0"): 12,
        ("dev", "1"): 30,
        ("test", "0"): 36,
        ("test", "1"): 120,
    }
    for r in rows:
        assert (r["song_id"] in cat) == bool(int(r["known"]))
        twins = [
            t
            for t in rows
            if t["song_id"] == r["song_id"] and t["seconds"] == r["seconds"]
        ]
        assert {t["condition"] for t in twins} == {"clean", "noise"}
        assert (
            len({(t["reference"], t["start_sample"], t["split"]) for t in twins}) == 1
        )


@pytest.mark.skipif(
    not Path("results/asr/complete.json").exists(), reason="need ASR records"
)
def test_frozen():
    rows = paired(Path("results/asr"))
    for r in rows:
        assert word_errors(r["reference"], r["transcript"])["wer"] == r["wer"]
    x = next(x for x in rows if not x["known"])
    failure = make_record(x, "wikipedia", [], None, error="timeout")
    cached = make_record(x, "wikipedia", [], 300, {"cached": True})
    summary = summarize([failure, cached])
    assert (
        summary["unknown_n"] == 1
        and summary["rejection"] == 1
        and summary["errors"] == 1
    )
    assert summary["timed_n"] == 0


@pytest.mark.skipif(
    not Path("results/study/metrics.json").exists(), reason="need reported results"
)
def test_blind_replay():
    folder = Path("results/study")
    info = read_json(folder / "run.json")
    idx = Index(read_json("data/catalog.json"), info["configuration"]["retrieval"])
    methods = {
        (r["clip"], r["method"]): r for r in read_log(folder / "predictions.jsonl")
    }
    pools = {x["clip"]: x["pool"] for x in read_log(folder / "test_pools.jsonl")}
    for x in paired(Path(info["asr"])):
        if x["split"] != "test":
            continue
        pool = idx.fuzzy(x["query"])
        assert pools[x["clip"]] == pool
        assert methods[x["clip"], "fuzzy"]["ranking"] == accept(pool, info["threshold"])
        assert methods[x["clip"], "exact"]["ranking"] == idx.exact(x["query"])
    if (folder / "local_lm").exists():
        for x in read_log(folder / "local_lm/predictions.jsonl"):
            assert {p["song_id"] for p in pools[x["clip"]]} == {
                p["song_id"] for p in x["metadata"]["scores"]
            }


@pytest.mark.skipif(
    not Path("results/study/metrics.json").exists(), reason="need study"
)
def test_all_published_decisions():
    import json

    from src.web_search import resolve

    folder = Path("results/study")
    rows = read_csv(folder / "per_clip.csv")
    assert len(rows) == 624 == len({(r["clip"], r["method"]) for r in rows})
    catalog = read_json("data/catalog.json")
    titles = {k: v["title"] for k, v in catalog.items()}
    inputs = {x["clip"]: x for x in paired(Path("results/asr"))}
    threshold = read_json(folder / "local_lm/run.json")["threshold"]
    for row in rows:
        x = inputs[row["clip"]]
        assert x["split"] == "test" and x["song_id"] == row["song_id"]
        ids = row["ranking"].split()
        assert len(set(ids)) == len(ids) and set(ids) <= set(titles)
        assert row["status"] == ("matched" if ids else "abstained")
        if x["known"]:
            assert int(row["top1"]) == int(ids[:1] == [x["song_id"]])
            assert int(row["top3"]) == int(x["song_id"] in ids[:3])
        else:
            assert int(row["rejected"]) == int(not ids)
        meta = json.loads(row["metadata"])
        if row["method"] == "wikipedia":
            if len(x["query"].split()) >= 3:
                assert meta["prefix"] == " ".join(x["query"].split()[:8])
                assert ids == resolve(meta["hits"], titles)
            else:
                assert not ids
        if row["method"] == "flan":
            assert ids == accept(meta["scores"], threshold)
