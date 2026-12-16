"""Supplementary transcription study. No retrieval outputs or prompts enter predictions."""

import argparse
import importlib.metadata as md
import sys
import time
from pathlib import Path

from .batch import batch, offline_reason
from .evaluate import paired
from .io_utils import append_json, digest, read_json, snapshot, utc, write_json
from .llm_client import Gateway
from .providers import provider
from .remote import RemoteError
from .transcribe import hardware


def observe(engine, x, name, model):
    start = time.perf_counter()
    try:
        transcript, meta = engine.transcribe(x)
        elapsed = 1000 * (time.perf_counter() - start)
        if meta.get("cached", False):
            elapsed = None
        error = None
    except RemoteError as exc:
        meta, error, transcript, elapsed = exc.meta, str(exc), None, None
    return dict(
        provider=name,
        requested=model,
        model=meta.get("model"),
        clip=x["clip"],
        sha256=x["sha256"],
        transcript=transcript,
        elapsed_ms=elapsed,
        error=error,
        metadata=meta,
        finished=utc(),
    )


def run(out, names=None, live=False, probes=None):
    cfg = read_json("experiments/transcription.json")
    gateway_cfg = read_json("experiments/gateway.json")
    asr = Path(gateway_cfg["reference_run"])
    names = names or cfg["providers"]
    if len(set(names)) != len(names) or any(x not in cfg["available"] for x in names):
        raise ValueError("Invalid provider list")
    test = [x for x in paired(asr) if x["split"] == cfg["split"]]
    # Validate the whole input set before any billable request.
    for x in test:
        if digest(x["path"]) != x["sha256"]:
            raise ValueError("Recording has changed")
    out.mkdir(exist_ok=False, parents=True)
    info = dict(
        started=utc(),
        cfg=cfg,
        requested=names,
        hardware=hardware(),
        local_asr=read_json("experiments/study.json")["asr"],
        inputs={x["clip"]: x["sha256"] for x in test},
        manifest_sha256=digest("data/manifest.csv"),
        source=snapshot("src/*.py"),
        python=sys.version,
        environment={d.name: d.version for d in md.distributions()},
        reference_asr=asr.as_posix(),
        probes={},
        unavailable={},
    )
    if probes:
        info["probe_record"] = probes.as_posix()
    log = out / "transcripts.jsonl"
    log.touch()
    write_json(out / "run.json", info)
    for name in names:
        model = cfg["available"][name]["model"]
        local = cfg["available"][name]["route"] == "local"
        if not local and not live:
            info["unavailable"][name] = offline_reason(
                read_json(probes) if probes else None, model
            )
            continue
        g = None
        try:
            if not local:
                g = Gateway()
                model = g.cloud_models.get(name, model)
                cfg["available"][name]["model"] = model
                info["gateway"] = dict(
                    base=g.base,
                    rates=g.prices,
                    workers=g.workers,
                    timeout=g.timeout,
                    retries=g.retries,
                    limits_before=g.limits.summary(),
                )
            engine = provider(name, cfg, g)
            if local:
                info["load_ms"] = engine.model.load_ms
            else:
                info["probes"][name] = engine.probe(g.discover())
        except RemoteError as exc:
            info["unavailable"][name] = str(exc)
            info["probes"][name] = dict(error=str(exc), metadata=exc.meta)
            continue
        write_json(out / "run.json", info)

        def worker(row, engine=engine, name=name, model=model):
            return observe(engine, row, name, model)

        count = 0
        for r in batch(test, worker, 1 if local else g.workers):
            count += 1
            append_json(log, r)
            if count % 20 == 0:
                print(name, count, "/", len(test), flush=True)
        for x in test[count:]:
            append_json(
                log,
                dict(
                    provider=name,
                    requested=model,
                    model=None,
                    clip=x["clip"],
                    sha256=x["sha256"],
                    transcript=None,
                    elapsed_ms=None,
                    error="Skipped after hard failure",
                    metadata={"attempts": 0},
                    finished=utc(),
                ),
            )
        if g:
            info["limits_after"] = g.limits.summary()
    info.update(finished=utc(), sha256=digest(log))
    write_json(out / "run.json", info)
    print("Completed", out, "Unavailable:", info["unavailable"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--providers", nargs="+", choices=["whisper", "gemini", "audio_chat"]
    )
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--live", action="store_true")
    choice.add_argument("--probes", type=Path)
    args = parser.parse_args()
    run(args.out, args.providers, args.live, args.probes)
