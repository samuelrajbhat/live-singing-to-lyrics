"""Replay a frozen ASR run. Calibrate on development songs, then score test only."""

import argparse
import time
from pathlib import Path

from .batch import fatal
from .io_utils import (
    append_json,
    digest,
    read_csv,
    read_json,
    read_log,
    snapshot,
    utc,
    write_csv,
    write_json,
)
from .llm_client import Gateway
from .matching import Index, accept, normalize, tune
from .remote import RemoteError
from .web_search import Wikipedia, resolve


def paired(asr):
    transcript_file = asr / "transcripts.jsonl"
    if digest(transcript_file) != read_json(asr / "complete.json")["sha256"]:
        raise ValueError("Changed ASR records")
    inputs = read_json(asr / "provenance.json")["state"]["inputs"]
    for file in (
        "data/manifest.csv",
        "data/catalog.json",
        "experiments/study.json",
        "experiments/csd.json",
    ):
        if digest(file) != inputs[file]:
            raise ValueError(f"Changed input {file}")
    manifest = read_csv("data/manifest.csv")
    source = {r["clip"]: r for r in manifest}
    rows = []
    for x in read_log(transcript_file):
        row = source.pop(x["clip"])
        if x["sha256"] != row["sha256"] or x["query"] != normalize(x["transcript"]):
            raise ValueError(x["clip"])
        rows.append(
            {
                **row,
                **x,
                "known": bool(int(row["known"])),
                "seconds": int(row["seconds"]),
            }
        )
    if source or len(rows) != len(manifest):
        raise ValueError("Incomplete ASR coverage")
    return rows


def timed(fn, *args):
    start = time.perf_counter()
    result = fn(*args)
    return result, 1000 * (time.perf_counter() - start)


def make_record(row, method, ranking, ms, meta=None, error=None):
    meta = meta or {}
    usable = error is None
    keys = [
        "clip",
        "song_id",
        "seconds",
        "known",
        "condition",
        "S",
        "D",
        "I",
        "N",
        "wer",
        "asr_ms",
        "decode_ms",
    ]
    base = {k: row[k] for k in keys}
    known = row["known"]
    cached = meta.get("cached", False)
    if cached:
        ms = None
    return dict(
        **base,
        method=method,
        status="error" if error else ("matched" if ranking else "abstained"),
        error=error,
        ranking=ranking,
        top1=int(ranking[:1] == [row["song_id"]]) if usable and known else None,
        top3=int(row["song_id"] in ranking[:3]) if usable and known else None,
        rejected=int(not ranking) if usable and not known else None,
        pool_hit=int(any(p["song_id"] == row["song_id"] for p in row["pool"]))
        if known and method in ("fuzzy", "llm")
        else None,
        retrieval_ms=ms,
        processing_ms=ms + row["asr_ms"] + row["decode_ms"] if ms is not None else None,
        cached=cached,
        attempts=meta.get("attempts", 0),
        estimated_usd=meta.get("estimated_usd") if meta else 0,
        metadata=meta,
    )


def remote_record(method, engine, x, titles, config):
    query = x["query"]
    start = time.perf_counter()
    extra = x["fuzzy_ms"] if method == "llm" else 0
    if not x["pool"]:
        return make_record(x, method, [], extra)
    try:
        if method == "llm":
            ranked, meta = engine.rerank(query, x["pool"])
            ms = extra + 1000 * (time.perf_counter() - start)
        else:
            prefix = " ".join(query.split()[: config["query_words"]])
            hits, meta = engine.search(prefix, config["max_results"])
            ranked, resolve_ms = timed(resolve, hits, titles)
            meta = {**meta, "prefix": prefix, "hits": hits}
            ms = meta["remote_ms"] + resolve_ms
        if any(s not in titles for s in ranked):
            raise RemoteError("Unknown song in prediction", meta)
        return make_record(x, method, ranked, ms, meta)
    except RemoteError as exc:
        return make_record(x, method, [], None, exc.meta, str(exc))


def run(asr, out, remote):
    rows = paired(asr)
    cat = read_json("data/catalog.json")
    titles = {k: v["title"] for k, v in cat.items()}
    config = read_json("experiments/study.json")
    idx = Index(cat, config["retrieval"])
    out.mkdir(exist_ok=False, parents=True)
    runinfo = dict(
        started=utc(),
        asr=asr.as_posix(),
        transcript_sha256=digest(asr / "transcripts.jsonl"),
        requested=["exact", "fuzzy", *remote],
        configuration=config,
        source=snapshot("src/*.py"),
    )
    write_json(out / "run.json", runinfo)
    dev = [x for x in rows if x["split"] == "dev"]
    test = [x for x in rows if x["split"] == "test"]
    for x in dev:
        x["pool"] = idx.fuzzy(x["query"])
        append_json(out / "dev_pools.jsonl", dict(clip=x["clip"], pool=x["pool"]))
    threshold, curve = tune(dev, config["retrieval"]["thresholds"])
    write_csv(out / "calibration.csv", curve)
    runinfo["threshold"] = threshold
    write_json(out / "run.json", runinfo)
    log = out / "predictions.jsonl"
    for x in test:
        query = x["query"]
        exact, ms = timed(idx.exact, query)
        append_json(log, make_record(x, "exact", exact, ms))
        x["pool"], x["fuzzy_ms"] = timed(idx.fuzzy, query)
        ranking, decision_ms = timed(accept, x["pool"], threshold)
        append_json(log, make_record(x, "fuzzy", ranking, x["fuzzy_ms"] + decision_ms))
        append_json(out / "test_pools.jsonl", dict(clip=x["clip"], pool=x["pool"]))
    print("Local predictions saved. Threshold", threshold, flush=True)
    for method in remote:
        try:
            engine = Wikipedia() if method == "wikipedia" else Gateway()
            if method != "wikipedia":
                runinfo["gateway"] = engine.settings()
                if not engine.key or (method == "umn_web" and not engine.tool):
                    raise ValueError("No UMN key or requested tool")
                if method == "llm":
                    runinfo["chat_probe"] = engine.validate_chat()
                elif method == "umn_web":
                    _, runinfo["web_probe"] = engine.search(
                        "traditional nursery rhyme", 1
                    )
            write_json(out / "run.json", runinfo)
        except (ValueError, RemoteError) as exc:
            if isinstance(exc, RemoteError):
                runinfo.setdefault("failed_probes", {})[method] = exc.meta
            runinfo.setdefault("unavailable", {})[method] = (
                str(exc)
                if isinstance(exc, RemoteError)
                else "Missing or invalid configuration"
            )
            continue
        blocked = None
        for i, x in enumerate(test, 1):
            r = (
                make_record(x, method, [], None, error=blocked)
                if blocked
                else remote_record(method, engine, x, titles, config["web"])
            )
            if r["error"] and fatal(r["metadata"]):
                blocked = "Further requests suspended after " + str(r["error"])
            append_json(log, r)
            if i % 20 == 0:
                print(method, i, "/", len(test), flush=True)
    runinfo.update(finished=utc(), predictions_sha256=digest(log), test_count=len(test))
    write_json(out / "run.json", runinfo)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asr", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--remote", nargs="+", choices=["wikipedia", "llm", "umn_web"], default=[]
    )
    args = parser.parse_args()
    run(args.asr, args.out, list(dict.fromkeys(args.remote)))
