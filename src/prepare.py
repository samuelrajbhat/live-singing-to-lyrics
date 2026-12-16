"""Derive disjoint catalog, development and test records from CSD English."""

import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import soundfile as sf

from .audio import RATE, load_audio, noisy
from .fetch import CSD, CSD_MD5
from .io_utils import digest, read_json, write_csv, write_json


def build(archive, c, root):
    songs = {}
    rows = []
    groups = {
        k: c[k] for k in ("test", "dev", "distractor", "unknown_test", "unknown_dev")
    }
    numbers = [i for ids in groups.values() for i in ids]
    if len(set(numbers)) != len(numbers):
        raise ValueError("Overlapping song groups")
    meta = json.loads(archive.read("CSD/english/metadata.json"))
    (root / "audio").mkdir(parents=True, exist_ok=True)
    for group, ids in groups.items():
        for i in ids:
            song = f"en{i:03}"
            take = song + "a"
            path = "CSD/english/"
            title = meta[take]["songname"]
            if not group.startswith("unknown"):
                lyrics = (
                    archive.read(path + "lyric/" + take + ".txt")
                    .decode("utf-8-sig")
                    .replace("\u200b", " ")
                    .strip()
                )
                songs[song] = dict(
                    title=title, lyrics=lyrics, source=take, license="CC BY-NC-SA 4.0"
                )
            if group == "distractor":
                continue
            # Derive the reference from released annotations only, never ASR.
            ref = (
                archive.read(path + "lyric/" + take + ".txt")
                .decode("utf-8-sig")
                .replace("\u200b", " ")
                .split()
            )
            if i == 22:
                ref[6] = "has"  # h_ae_z in the phonetic annotation
            if i == 45:
                ref.insert(22, "it")  # d_r_a_p i_t in CSV, first instance
            notes = list(
                csv.DictReader(
                    io.StringIO(
                        archive.read(path + "csv/" + take + ".csv").decode("utf-8-sig")
                    )
                )
            )
            start = round((float(notes[0]["start"]) - c["lead_seconds"]) * RATE)
            original = load_audio(
                io.BytesIO(archive.read(path + "wav/" + take + ".wav"))
            )
            if start < 0 or start + max(c["seconds"]) * RATE > len(original):
                raise ValueError(f"Invalid bounds for {take}")
            for seconds, n in zip(
                c["seconds"], c["reference_word_counts"][str(i)], strict=True
            ):
                if not 0 < n <= len(ref):
                    raise ValueError("Missing reference")
                clean = original[start : start + seconds * RATE]
                seed = c["seed"] + 100 * i + seconds
                mix, scale = noisy(clean, c["snr_db"], seed)
                for condition, audio in [("clean", clean), ("noise", mix)]:
                    clip = f"{take}_{seconds:02}_{condition}"
                    output = root / "audio" / (clip + ".wav")
                    sf.write(output, audio, RATE, subtype="PCM_16")
                    rows.append(
                        dict(
                            clip=clip,
                            song_id=song,
                            title=title,
                            split=group.split("_")[-1],
                            known=int(song in songs),
                            recording=take,
                            singer="CSD_01",
                            mode="studio_sung_vocal",
                            condition=condition,
                            seconds=seconds,
                            rate=RATE,
                            start_sample=start,
                            snr_db=c["snr_db"] if condition == "noise" else "",
                            seed=seed if condition == "noise" else "",
                            attenuation_divisor=scale if condition == "noise" else 1,
                            path=output.as_posix(),
                            sha256=digest(output),
                            reference=" ".join(ref[:n]),
                            reference_type="CSD_syllable_review",
                            corpus=c["corpus"],
                            license="CC BY-NC-SA 4.0",
                        )
                    )
    write_json(root / "catalog.json", songs)
    write_csv(root / "manifest.csv", rows)
    print(len(songs), "catalog songs,", len(rows), "clips.")


def main():
    if digest(CSD, "md5") != CSD_MD5:
        raise ValueError("Invalid CSD archive. Run python -m src.fetch")
    with ZipFile(CSD) as archive:
        build(archive, read_json("experiments/csd.json"), Path("data"))


if __name__ == "__main__":
    main()
