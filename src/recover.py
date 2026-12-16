"""Recover only failed or skipped Gateway rankings, preserving original decisions."""

import argparse
import shutil
from pathlib import Path

from .batch import fatal
from .evaluate import remote_record
from .experiment_b import frozen_inputs
from .io_utils import append_json, digest, read_json, read_log, utc, write_json
from .llm_client import Gateway
from .report import generate


def recover(parent, out):
    info = read_json(parent / "run.json")
    if info.get("unavailable") or info["predictions_sha256"] != digest(
        parent / "predictions.jsonl"
    ):
        raise ValueError("Missing or mismatched source run")
    gateway = Gateway(info["gateway"]["model"])
    settings = gateway.settings()
    for k in (
        "base",
        "model",
        "prompt",
        "schema",
        "max_completion_tokens",
        "reasoning_effort",
    ):
        if info["gateway"].get(k, "default") != settings.get(k, "default"):
            raise ValueError("Model settings changed. Use a fresh comparison.")
    _, test, _, titles = frozen_inputs(Path(info["parent"]), Path(info["asr"]))
    test = {x["clip"]: x for x in test}
    records = read_log(parent / "predictions.jsonl")
    if not any(r["method"] == "llm" and r["error"] for r in records):
        raise ValueError("No failed rankings")
    out.mkdir(exist_ok=False, parents=True)
    for file in ("test_pools.jsonl", "dev_pools.jsonl", "calibration.csv"):
        shutil.copyfile(parent / file, out / file)
    if digest(out / "test_pools.jsonl") != info["pools_sha256"]:
        raise ValueError("Pool drift")
    info["recovery"] = dict(
        parent=parent.as_posix(),
        original_sha256=info["predictions_sha256"],
        started=utc(),
        probe=gateway.validate_chat(),
        settings=settings,
        attempted=[],
    )
    stop = False
    for original in records:
        r = original
        if original["method"] == "llm" and original["error"] and not stop:
            clip = original["clip"]
            info["recovery"]["attempted"].append(clip)
            r = remote_record("llm", gateway, test[clip], titles, {})
            r["metadata"]["previous_error"] = original["error"]
            if original["attempts"]:
                r["metadata"]["previous_attempt"] = original["metadata"]
                r["attempts"] += original["attempts"]
                if (
                    original["estimated_usd"] is not None
                    and r["estimated_usd"] is not None
                ):
                    r["estimated_usd"] += original["estimated_usd"]
                for field in ("retrieval_ms", "processing_ms"):
                    if r[field] is not None:
                        r[field] += original["metadata"].get("remote_ms", 0)
            stop = bool(r["error"] and fatal(r["metadata"]))
        append_json(out / "predictions.jsonl", r)
    info.update(
        predictions_sha256=digest(out / "predictions.jsonl"),
        finished=utc(),
        limits_after=gateway.limits.summary(),
    )
    write_json(out / "run.json", info)
    generate(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    recover(a.parent, a.out)
