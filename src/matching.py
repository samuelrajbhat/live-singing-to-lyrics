"""Deterministic passage retrieval. A candidate contains no evaluation labels."""

import re
import unicodedata

from rapidfuzz import fuzz, process


def normalize(text):
    text = (
        unicodedata.normalize("NFKC", text).casefold().replace("’", "").replace("'", "")
    )
    return " ".join(re.findall("[a-z0-9]+", text))


class Index:
    def __init__(self, catalog, config):
        self.catalog = catalog
        self.cfg = config
        self.texts = {k: normalize(v["lyrics"]) for k, v in catalog.items()}
        self.windows = {}

    def passages(self, song, size):
        key = song, size
        if key not in self.windows:
            words = self.texts[song].split()
            self.windows[key] = [
                " ".join(words[i : i + size])
                for i in range(max(1, len(words) - size + 1))
            ]
        return self.windows[key]

    def exact(self, query):
        if len(query.split()) < self.cfg["min_words"]:
            return []
        return sorted(
            k for k, text in self.texts.items() if f" {query} " in f" {text} "
        )

    def fuzzy(self, query):
        length = len(query.split())
        if length < self.cfg["min_words"]:
            return []
        sizes = sorted({max(1, round(r * length)) for r in self.cfg["length_ratios"]})
        hits = []
        for song in self.texts:
            best = None
            for size in sizes:
                passage, score, offset = process.extractOne(
                    query, self.passages(song, size), scorer=fuzz.ratio, processor=None
                )
                if best is None or score > best["score"]:
                    best = dict(
                        song_id=song, score=score, offset=offset, passage=passage
                    )
            hits.append(best)
        return sorted(hits, key=lambda x: (-x["score"], x["song_id"]))[: self.cfg["k"]]


def accept(pool, threshold):
    if not pool or pool[0]["score"] < threshold:
        return []
    return [item["song_id"] for item in pool]


def tune(samples, thresholds):
    """Equal weight on known top-1 and unknown rejection. Prefer stricter ties."""
    known = [x for x in samples if x["known"]]
    unknown = [x for x in samples if not x["known"]]
    if not known or not unknown:
        raise ValueError("Need known and unknown development samples")
    scores = []
    for threshold in thresholds:
        top1 = sum(
            accept(x["pool"], threshold)[:1] == [x["song_id"]] for x in known
        ) / len(known)
        reject = sum(not accept(x["pool"], threshold) for x in unknown) / len(unknown)
        scores.append(
            dict(
                threshold=threshold,
                known_top1=top1,
                rejection=reject,
                objective=(top1 + reject) / 2,
            )
        )
    return max(scores, key=lambda x: (x["objective"], x["threshold"]))[
        "threshold"
    ], scores
