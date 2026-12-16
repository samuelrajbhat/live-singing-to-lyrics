"""Aggregate predictions with explicit denominators and paired song-level uncertainty."""

import numpy as np


def pct(values, p):
    clean = [v for v in values if v is not None]
    return float(np.percentile(clean, p)) if clean else None


def rate(rows, field):
    values = [x[field] for x in rows if x[field] is not None]
    return sum(values) / len(values) if values else None


def pooled_wer(rows):
    n = sum(r["N"] for r in rows)
    return sum(r["S"] + r["D"] + r["I"] for r in rows) / n if n else None


def wer_bin(x):
    return (
        "zero"
        if x == 0
        else ("(0,.25]" if x <= 0.25 else ("(.25,.5]" if x <= 0.5 else ">.5"))
    )


def summarize(rows):
    usable = [x for x in rows if x["status"] != "error"]
    known = [x for x in usable if x["known"]]
    unk = [x for x in usable if not x["known"]]
    timed = [x for x in usable if x["processing_ms"] is not None]
    result = dict(
        requested=len(rows),
        errors=len(rows) - len(usable),
        known_n=len(known),
        correct=sum(x["top1"] for x in known),
        top1=rate(known, "top1"),
        top3=rate(known, "top3"),
        known_abstentions=sum(x["status"] == "abstained" for x in known),
        unknown_n=len(unk),
        unknown_rejected=sum(x["rejected"] for x in unk),
        rejection=rate(unk, "rejected"),
        false_matches=sum(1 - x["rejected"] for x in unk),
        recall_at_k=rate(known, "pool_hit"),
        known_wer=pooled_wer(known),
        unknown_wer=pooled_wer(unk),
        timed_n=len(timed),
        cached=sum(x["cached"] for x in rows),
        attempts=sum(x["attempts"] for x in rows),
        estimated_usd=sum(x["estimated_usd"] for x in rows)
        if all(x["estimated_usd"] is not None for x in rows)
        else None,
    )
    for field in ("asr_ms", "decode_ms", "retrieval_ms", "processing_ms"):
        for p in (50, 95):
            result[f"{field}_p{p}"] = pct(
                [
                    x[field]
                    for x in (usable if field in ("asr_ms", "decode_ms") else timed)
                ],
                p,
            )
    return result


def bootstrap(rows, seed, n):
    """Resample whole song blocks. Each item carries its song ID and clip value."""
    by = {}
    for song, value in rows:
        by.setdefault(song, []).append(value)
    if not by:
        return None, None
    blocks = list(by.values())
    idx = np.random.default_rng(seed).integers(len(blocks), size=(n, len(blocks)))
    counts = np.array([len(x) for x in blocks])[idx].sum(axis=1)
    totals = np.array([sum(x) for x in blocks])[idx].sum(axis=1)
    return tuple(float(x) for x in np.quantile(totals / counts, [0.025, 0.975]))


def compare(a, b, seed, n):
    pairs = {x["clip"]: x for x in a if x["top1"] is not None}
    deltas = [
        (x["song_id"], x["top1"] - pairs[x["clip"]]["top1"])
        for x in b
        if x["top1"] is not None and x["clip"] in pairs
    ]
    lo, hi = bootstrap(deltas, seed, n)
    values = [v for s, v in deltas]
    return dict(
        paired_n=len(values),
        songs=len({s for s, v in deltas}),
        gains=values.count(1),
        losses=values.count(-1),
        difference=sum(values) / len(values) if values else None,
        low=lo,
        high=hi,
    )
