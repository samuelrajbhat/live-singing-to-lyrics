"""Freeze ASR outputs once, with timing and input provenance. Resumable."""

import argparse
import importlib.metadata as md
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

from jiwer import process_words

from .audio import RATE, Recognizer, load_audio
from .fetch import WEIGHTS
from .io_utils import (
    append_json,
    digest,
    read_csv,
    read_json,
    read_log,
    snapshot,
    utc,
    write_json,
)
from .matching import normalize


def hardware():
    info = dict(platform=platform.platform(), cpu=platform.processor())
    if sys.platform == "win32":
        script = "(Get-CimInstance Win32_Processor).Name; (Get-CimInstance Win32_Processor).NumberOfCores; (Get-CimInstance Win32_OperatingSystem).TotalVisibleMemorySize; (Get-CimInstance Win32_VideoController).Name"
        data = (
            subprocess.check_output(
                ["powershell.exe", "-NoProfile", "-Command", script], text=True
            )
            .strip()
            .splitlines()
        )
        info.update(
            cpu=data[0],
            physical_cores=int(data[1]),
            memory_kib=int(data[2]),
            graphics=data[3:],
        )
    return info


def word_errors(ref, hyp):
    normalized = normalize(ref)
    if not normalized:
        raise ValueError("Cannot evaluate without a reference")
    d = process_words(normalized, normalize(hyp))
    return dict(
        S=d.substitutions,
        D=d.deletions,
        I=d.insertions,
        N=len(normalized.split()),
        wer=d.wer,
    )


def validate(manifest, catalog):
    seen = set()
    splits = {}
    for x in manifest:
        if x["clip"] in seen or (x["song_id"] in catalog) != bool(int(x["known"])):
            raise ValueError("Duplicate clip or inconsistent catalog membership")
        if (
            x["split"] not in ("test", "dev")
            or splits.setdefault(x["song_id"], x["split"]) != x["split"]
        ):
            raise ValueError("Split leakage")
        if digest(x["path"]) != x["sha256"]:
            raise ValueError(f"Audio changed for {x['clip']}")
        seen.add(x["clip"])


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    manifest = read_csv("data/manifest.csv")
    validate(manifest, read_json("data/catalog.json"))
    c = read_json("experiments/study.json")
    random.Random(c["order_seed"]).shuffle(manifest)
    meta = out / "provenance.json"
    logfile = out / "transcripts.jsonl"
    inputs = {
        p: digest(p)
        for p in (
            "data/manifest.csv",
            "data/catalog.json",
            "experiments/csd.json",
            "experiments/study.json",
            "src/audio.py",
            "src/transcribe.py",
            "src/matching.py",
            "src/prepare.py",
        )
    }
    state = dict(
        inputs=inputs,
        asr=c["asr"],
        weights=WEIGHTS,
        hardware=hardware(),
        python=sys.version,
        packages={d.name: d.version for d in md.distributions()},
    )
    if meta.exists():
        previous = read_json(meta)
        if previous["state"] != state:
            raise ValueError(
                "Environment or inputs changed. Choose a new output directory."
            )
    else:
        if logfile.exists():
            raise FileExistsError(logfile)
        write_json(
            meta,
            dict(
                started=utc(), state=state, configuration=snapshot("experiments/*.json")
            ),
        )
    done = {x["clip"] for x in read_log(logfile)} if logfile.exists() else set()
    if len(done) == len(manifest):
        print("Already completed")
        return
    recognizer = Recognizer(c["asr"])
    append_json(
        out / "sessions.jsonl",
        dict(started=utc(), load_ms=recognizer.load_ms, prior=len(done)),
    )
    for j, row in enumerate(manifest, 1):
        if row["clip"] in done:
            continue
        start = time.perf_counter()
        samples = load_audio(row["path"])
        decode_ms = 1000 * (time.perf_counter() - start)
        if len(samples) != int(row["seconds"]) * RATE:
            raise ValueError(row["clip"])
        raw, ms = recognizer.transcribe(samples)
        record = dict(
            clip=row["clip"],
            sha256=row["sha256"],
            transcript=raw,
            query=normalize(raw),
            asr_ms=ms,
            decode_ms=decode_ms,
            finished=utc(),
            **word_errors(row["reference"], raw),
        )
        append_json(logfile, record)
        if j == 1 or j % 10 == 0:
            print(j, "of", len(manifest), row["clip"], round(ms), "ms", flush=True)
    write_json(
        out / "complete.json",
        dict(finished=utc(), sha256=digest(logfile), count=len(manifest)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
