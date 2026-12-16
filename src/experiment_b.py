"""Primary study. Reuse the immutable Whisper, exact, RapidFuzz and Wikipedia evidence."""

import argparse
import shutil
from pathlib import Path

from .batch import batch, offline_reason
from .evaluate import make_record, paired, remote_record
from .io_utils import (
    append_json,
    digest,
    read_json,
    read_log,
    snapshot,
    utc,
    write_json,
)
from .llm_client import Gateway
from .matching import Index, accept
from .remote import RemoteError
from .report import generate
from .web_search import resolve


def frozen_inputs(source, asr):
    manifest = paired(asr)
    parent = read_json(source / "run.json")
    if parent["transcript_sha256"] != digest(asr / "transcripts.jsonl") or parent[
        "predictions_sha256"
    ] != digest(source / "predictions.jsonl"):
        raise ValueError("Frozen study changed")
    original = read_log(source / "predictions.jsonl")
    if (source / "web_recovery.json").exists():
        recovery = read_json(source / "web_recovery.json")
        if recovery["parent"] != parent["predictions_sha256"]:
            raise ValueError("Mismatched web lookup log")
        original = [
            recovery["replacements"].get(x["clip"], x)
            if x["method"] == "wikipedia" and x["error"]
            else x
            for x in original
        ]
    lookup = {(r["method"], r["clip"]): r for r in original}
    cat = read_json("data/catalog.json")
    idx = Index(cat, parent["configuration"]["retrieval"])
    titles = {k: v["title"] for k, v in cat.items()}
    pools = {p["clip"]: p["pool"] for p in read_log(source / "test_pools.jsonl")}
    test = []
    retained = []
    for x in manifest:
        if x["split"] != "test":
            continue
        clip = x["clip"]
        q = x["query"]
        x["pool"] = pools[clip]
        fuzzy = lookup["fuzzy", clip]
        x["fuzzy_ms"] = fuzzy["retrieval_ms"]
        web = lookup["wikipedia", clip]
        if (
            x["pool"] != idx.fuzzy(q)
            or accept(x["pool"], parent["threshold"]) != fuzzy["ranking"]
        ):
            raise ValueError("Candidate drift")
        if idx.exact(q) != lookup["exact", clip]["ranking"]:
            raise ValueError("Exact result changed")
        if x["pool"] and not web["error"]:
            prefix = " ".join(
                q.split()[: parent["configuration"]["web"]["query_words"]]
            )
            if (
                prefix != web["metadata"]["prefix"]
                or resolve(web["metadata"]["hits"], titles) != web["ranking"]
            ):
                raise ValueError("Search query or title resolution changed")
        test.append(x)
        retained.extend([lookup["exact", clip], fuzzy, web])
    return parent, test, retained, titles


def run(out, live=False, model=None, probes=None):
    cfg = read_json("experiments/gateway.json")
    source = Path(cfg["retrieval_run"])
    asr = Path(cfg["reference_run"])
    parent, test, baseline, titles = frozen_inputs(source, asr)
    out.mkdir(exist_ok=False, parents=True)
    for name in ("calibration.csv", "test_pools.jsonl", "dev_pools.jsonl"):
        shutil.copyfile(source / name, out / name)
    logfile = out / "predictions.jsonl"
    for row in baseline:
        append_json(logfile, row)
    config = dict(
        started=utc(),
        asr=str(asr),
        transcript_sha256=parent["transcript_sha256"],
        test_count=len(test),
        threshold=parent["threshold"],
        configuration=parent["configuration"],
        requested=["exact", "fuzzy", "wikipedia", "llm"],
        source=snapshot("src/*.py"),
        parent=source.as_posix(),
        archived_timings=["exact", "fuzzy", "wikipedia"],
        parent_hash=parent["predictions_sha256"],
        pools_sha256=digest(out / "test_pools.jsonl"),
        unavailable={},
    )
    g = None
    try:
        g = Gateway(model)
        config["gateway"] = g.settings()
        if live:
            config["probe"] = g.validate_chat()
        else:
            config["unavailable"]["llm"] = offline_reason(
                read_json(probes) if probes else None, g.model
            )
            if probes:
                config["probe_record"] = probes.as_posix()
    except (ValueError, RemoteError) as exc:
        config["unavailable"]["llm"] = (
            str(exc) if isinstance(exc, RemoteError) else "Invalid local configuration"
        )
        if isinstance(exc, RemoteError):
            config["probe_failure"] = exc.meta
    write_json(out / "run.json", config)
    if "llm" not in config["unavailable"]:

        def worker(x):
            return remote_record("llm", g, x, titles, {})

        count = 0
        for r in batch(test, worker, g.workers):
            append_json(logfile, r)
            count += 1
        for x in test[count:]:
            append_json(
                logfile,
                make_record(
                    x,
                    "llm",
                    [],
                    None,
                    {"attempts": 0},
                    error="Skipped after hard failure",
                ),
            )
        config["limits_after"] = g.limits.summary()
    config.update(finished=utc(), predictions_sha256=digest(logfile))
    write_json(out / "run.json", config)
    generate(out)
    if config["unavailable"]:
        print("Unavailable:", config["unavailable"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--model")
    option = parser.add_mutually_exclusive_group()
    option.add_argument("--live", action="store_true")
    option.add_argument("--probes", type=Path)
    a = parser.parse_args()
    run(a.out, a.live, a.model, a.probes)
