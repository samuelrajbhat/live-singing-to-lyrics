"""Identify one recorded or live window and display only local, licensed lyrics."""

import argparse
import time
from pathlib import Path

from .audio import RATE, Recognizer, load_audio, microphone, save_audio
from .io_utils import read_json
from .matching import Index, accept, normalize


def render(ranked, catalog):
    if not ranked:
        return "No confident match. Try another phrase."
    song = catalog[ranked[0]]
    return (
        f"\n{song['title']}\n{'─' * 40}\n{song['lyrics']}\n\n"
        "CSD • Choi et al., KAIST • CC BY-NC-SA 4.0\n"
        "https://doi.org/10.5281/zenodo.4785016 • https://creativecommons.org/licenses/by-nc-sa/4.0/"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--file", type=Path)
    group.add_argument("--mic", type=float, metavar="SECONDS")
    parser.add_argument("--device", type=int)
    parser.add_argument(
        "--save", type=Path, help="Optional private WAV output from microphone"
    )
    parser.add_argument("--run", type=Path, default=Path("results/study"))
    parser.add_argument("--threshold", type=float)
    args = parser.parse_args()
    cfg = read_json("experiments/study.json")
    cat = read_json("data/catalog.json")
    idx = Index(cat, cfg["retrieval"])
    threshold = (
        args.threshold
        if args.threshold is not None
        else read_json(args.run / "run.json")["threshold"]
    )
    asr = Recognizer(cfg["asr"])
    if args.file:
        audio = load_audio(args.file)
    else:
        print(f"Listening for {args.mic:g} s ...", flush=True)
        start = time.perf_counter()
        audio = microphone(args.mic, args.device)
        print(
            f"Captured {len(audio) / RATE:g} s in {time.perf_counter() - start:.2f} s"
        )
        if args.save:
            save_audio(args.save, audio)
    raw, ms = asr.transcribe(audio)
    pool = idx.fuzzy(normalize(raw))
    print(f"Whisper ({ms:.0f} ms)  {raw}")
    print(render(accept(pool, threshold), cat))


if __name__ == "__main__":
    main()
