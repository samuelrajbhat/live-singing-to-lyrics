"""One recovery pass for failed Wikipedia lookups only. Preserve original records."""

import argparse
from pathlib import Path

from .evaluate import paired, remote_record
from .io_utils import digest, read_json, read_log, utc, write_json
from .web_search import Wikipedia


def recover(run):
    info = read_json(run / "run.json")
    if info.get("predictions_sha256") != digest(run / "predictions.jsonl"):
        raise ValueError("Unfinished or changed run")
    path = run / "web_recovery.json"
    if path.exists():
        raise FileExistsError(path)
    errors = [
        x
        for x in read_log(run / "predictions.jsonl")
        if x["method"] == "wikipedia" and x["status"] == "error"
    ]
    if not errors:
        print("No Wikipedia failures")
        return
    rows = {x["clip"]: x for x in paired(Path(info["asr"]))}
    pools = {x["clip"]: x["pool"] for x in read_log(run / "test_pools.jsonl")}
    titles = {k: v["title"] for k, v in read_json("data/catalog.json").items()}
    engine = Wikipedia()
    recovered = {}
    for original in errors:
        key = original["clip"]
        if original["metadata"].get("http_status") != 200:
            continue
        x = rows[key]
        x["pool"] = pools[key]
        r = remote_record("wikipedia", engine, x, titles, info["configuration"]["web"])
        r["attempts"] += original["attempts"]
        r["metadata"]["prior_failure"] = original["metadata"]
        if r["retrieval_ms"] is not None:
            r["retrieval_ms"] += original["metadata"]["remote_ms"]
            r["processing_ms"] += original["metadata"]["remote_ms"]
        recovered[key] = r
    write_json(
        path, dict(at=utc(), parent=info["predictions_sha256"], replacements=recovered)
    )
    print(len(recovered), "retried of", len(errors), "initial failures")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    recover(parser.parse_args().run)
