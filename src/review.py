"""Local listening review. A human must explicitly approve or correct each window."""

import argparse
from pathlib import Path

from .io_utils import append_json, read_csv, read_log, utc
from .matching import normalize
from .providers import checked


def key(x):
    return (x["recording"], int(x["start_sample"]), int(x["seconds"]))


def reviewed(path, rows):
    clean = {x["clip"]: x for x in rows if x["condition"] == "clean"}
    accepted = {}
    if path:
        for entry in read_log(path):
            record = clean.get(entry["clip"])
            if (
                not record
                or record["sha256"] != entry["sha256"]
                or not normalize(entry["reference"])
                or not entry.get("reviewer")
                or not entry.get("reviewed_at")
            ):
                raise ValueError("Invalid or stale review entry")
            accepted[key(record)] = entry["reference"]
    return accepted


def review(out, reviewer):
    import sounddevice as sd
    import soundfile as sf

    rows = [x for x in read_csv("data/manifest.csv") if x["split"] == "test"]
    complete = reviewed(out if out.exists() else None, rows)
    out.parent.mkdir(exist_ok=True, parents=True)
    for item in rows:
        if item["condition"] != "clean" or key(item) in complete:
            continue
        audio, sr = sf.read(checked(item), dtype="float32")
        while True:
            print(item["clip"], "  Listen before reviewing the annotation.")
            sd.play(audio, sr, blocking=True)
            print("Current annotation", item["reference"])
            action = (
                input("[a] approve, [e] edit, [r] replay, [s] skip, [q] quit > ")
                .strip()
                .lower()
            )
            if action == "q":
                return
            if action == "s":
                break
            if action not in ("e", "a"):
                continue
            text = (
                item["reference"]
                if action == "a"
                else input("Words actually sung > ").strip()
            )
            if not normalize(text):
                continue
            append_json(
                out,
                dict(
                    clip=item["clip"],
                    sha256=item["sha256"],
                    reviewed_at=utc(),
                    reviewer=reviewer,
                    reference=text,
                ),
            )
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reviewer", required=True, help="Use a pseudonym")
    parser.add_argument("--out", type=Path, default=Path("data/private/review.jsonl"))
    a = parser.parse_args()
    if not a.reviewer.strip():
        parser.error("Enter a non-empty reviewer ID")
    review(a.out, a.reviewer.strip())
