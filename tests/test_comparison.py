"""Credential-free checks over the actual artifacts and local controls."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from src.batch import batch
from src.catalog import parse
from src.experiment_b import frozen_inputs
from src.io_utils import digest, read_json, read_log
from src.limits import Limits
from src.llm_client import Gateway, ranking_schema
from src.providers import provider
from src.remote import RemoteError
from src.review import reviewed
from src.score_asr import collect, metrics, summary
from src.umn_http import price


def test_reserve_and_reopen(tmp_path):
    db = tmp_path / "test.sqlite"
    limits = Limits(2, 0.5, db)
    item = limits.reserve("local", "unit", 0.45)
    with pytest.raises(RemoteError):
        limits.reserve("local", "unit", 0.10)
    limits.finish(item, 200, 1, 0.05)
    limits.reserve("local", "unit", 0.4)
    with pytest.raises(RemoteError):
        Limits(2, 0.5, db).reserve("local", "unit", 0)


def test_concurrent_reservation(tmp_path):
    limits = Limits(50, 0.1, tmp_path / "guard.sqlite")

    def attempt(_):
        try:
            limits.reserve("local", "check", 0.025)
            return True
        except RemoteError:
            return False

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert sum(pool.map(attempt, range(12))) == 4


def test_batch_stops_on_limit():
    def stopped(_):
        return {"error": "limit", "metadata": {"limit": True}}

    assert len(list(batch(range(100), stopped, 2))) == 2


def test_catalog_and_env(monkeypatch, tmp_path):
    export = Path("../UMN_GATEWAY_MODELS.txt")
    if export.exists():
        assert parse(export) == read_json("experiments/team_models.json")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("UMN_API_KEY", "")
    monkeypatch.setenv("UMN_LLM_MODEL", "gpt-6.1-sol")
    assert Gateway().model == "gpt-6.1-sol"
    assert Gateway("light").rates == [0.10, 0.5]
    assert price(
        "gpt-6.1-sol", dict(prompt_tokens=500, completion_tokens=50), Gateway().rates
    ) == pytest.approx(0.0015)
    monkeypatch.setenv("UMN_LLM_MODEL", "azure_ai/gpt-6.1-sol")
    with pytest.raises(ValueError):
        Gateway()


def test_real_probe_records():
    base = Path("results/probes")
    if not (base / "team_catalog.json").exists():
        pytest.skip("No saved checks")
    first = read_json(base / "team_catalog.json")
    discovery = first["discovery"]
    assert discovery["metadata"]["http_status"] == 200
    assert not discovery["missing_aliases"]
    assert (
        discovery["catalog_sha256"]
        == read_json("experiments/team_models.json")["source_sha256"]
    )
    for file, model in [
        ("team_catalog", "gpt-6.1-sol"),
        ("luna_none", "gpt-6-luna"),
        ("remaining", "gemini-3.5-transcribe"),
        ("remaining", "gpt-audio-1.5"),
    ]:
        result = read_json(base / (file + ".json"))["checks"][model]
        assert result["status"] == "validated"
        assert result["metadata"]["http_status"] == 200
        assert result["metadata"]["estimated_usd"] > 0
        assert result["metadata"]["usage"]["total_tokens"] > 0
        if "ranking" in result:
            assert sorted(result["ranking"]) == ["a", "b"]
        else:
            assert result["transcript"] and result["clip"] == "en042a_05_clean"


def test_cloud_gated():
    obj = provider("gemini", read_json("experiments/transcription.json"), object())
    with pytest.raises(RemoteError):
        obj.transcribe({})
    assert [
        x["minItems"] for x in ranking_schema(5)["properties"]["ranking"]["anyOf"]
    ] == [0, 5]


def test_asr_errors():
    data = metrics("A bird's song", "")
    assert data["cer"] == data["wer"] == 1
    assert metrics("one two", "onetwo")["cer"] == 0
    assert metrics("ab", "a")["cer"] == 0.5
    with pytest.raises(ValueError):
        metrics("", "")


def test_no_review_not_verified():
    assert reviewed(None, []) == {}


def test_real_a():
    folders = [Path("results/experiment_a"), Path("results/a_gemini")]
    if not all((x / "run.json").exists() for x in folders):
        pytest.skip("No comparison")
    rows, info = collect(folders, None)
    assert len(rows) == 312 and info["paired_n"] == 156
    assert (
        info["reference_type"] == "annotation_provisional"
        and info["reviewed_clean_windows"] == 0
    )
    left = {x["clip"]: x for x in rows if x["provider"] == "whisper"}
    right = {x["clip"]: x for x in rows if x["provider"] == "gemini"}
    old = {x["clip"]: x for x in read_log("results/asr/transcripts.jsonl")}
    assert all(
        x["sha256"] == right[k]["sha256"] and x["transcript"] == old[k]["transcript"]
        for k, x in left.items()
    )
    assert summary(list(right.values()))["empty"] == 67
    assert summary(list(left.values()))["words"] == 2664


def test_real_b():
    _, test, base, _ = frozen_inputs(Path("results/study"), Path("results/asr"))
    assert len(test) == 156 and len(base) == 468
    for folder in ("b_sol_recovered", "b_luna_none", "b_luna_recovered"):
        root = Path("results") / folder
        if not (root / "metrics.json").exists():
            continue
        info = read_json(root / "run.json")
        assert info["transcript_sha256"] == digest("results/asr/transcripts.jsonl")
        pools = {x["clip"]: x["pool"] for x in read_log(root / "test_pools.jsonl")}
        for r in read_log(root / "predictions.jsonl"):
            if r["method"] != "llm":
                continue
            if r["error"]:
                assert r["top1"] is None and r["rejected"] is None
            elif r["ranking"]:
                assert sorted(r["ranking"]) == sorted(
                    x["song_id"] for x in pools[r["clip"]]
                )
            elif r["known"]:
                assert r["top1"] == 0
