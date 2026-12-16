"""Offline error rates on matched recordings, with separate annotation and human scores."""

import argparse
import json
from pathlib import Path

from rapidfuzz.distance import Levenshtein

from .io_utils import digest, read_csv, read_json, read_log, write_csv, write_json
from .matching import normalize
from .review import key, reviewed
from .statistics import pct
from .transcribe import word_errors


def metrics(reference, transcript):
    ref = normalize(reference).replace(" ", "")
    hyp = normalize(transcript).replace(" ", "")
    if not ref:
        raise ValueError("Empty reference")
    edits = Levenshtein.distance(ref, hyp)
    return dict(
        **word_errors(reference, transcript),
        chars=len(ref),
        char_edits=edits,
        cer=edits / len(ref),
    )


def summary(rows):
    words = sum(x["N"] for x in rows)
    chars = sum(x["chars"] for x in rows)
    costs = [x["estimated_usd"] for x in rows]
    lat = [x["elapsed_ms"] for x in rows if x["elapsed_ms"] is not None]
    return dict(
        n=len(rows),
        empty=sum(not normalize(x["transcript"]) for x in rows),
        substitutions=sum(x["S"] for x in rows),
        deletions=sum(x["D"] for x in rows),
        insertions=sum(x["I"] for x in rows),
        char_edits=sum(x["char_edits"] for x in rows),
        words=words,
        chars=chars,
        wer=sum(x["S"] + x["I"] + x["D"] for x in rows) / words,
        cer=sum(x["char_edits"] for x in rows) / chars,
        median_wer=pct([x["wer"] for x in rows], 50),
        median_cer=pct([x["cer"] for x in rows], 50),
        timed_n=len(lat),
        p50_ms=pct(lat, 50),
        p95_ms=pct(lat, 95),
        attempts=sum(x["attempts"] for x in rows),
        tokens=sum(x["tokens"] for x in rows if x["tokens"] is not None)
        if any(x["tokens"] is not None for x in rows)
        else None,
        estimated_usd=sum(costs) if None not in costs else None,
    )


def collect(folders, review):
    source = read_csv("data/manifest.csv")
    table = {x["clip"]: x for x in source if x["split"] == "test"}
    references = reviewed(review, table.values())
    included = {k for k, x in table.items() if not review or key(x) in references}
    if not included:
        raise ValueError("No reviewed test pairs")
    all_rows = []
    unavailable = {}
    failures = []
    providers = set()
    fingerprints = {}
    for folder in folders:
        run = read_json(folder / "run.json")
        file = folder / "transcripts.jsonl"
        if (
            digest(file) != run["sha256"]
            or run["manifest_sha256"] != digest("data/manifest.csv")
            or run["inputs"] != {k: x["sha256"] for k, x in table.items()}
        ):
            raise ValueError("Experiment A input or log changed")
        fingerprints[folder.as_posix()] = run["sha256"]
        unavailable.update(run["unavailable"])
        names = set(run["requested"]) - set(run["unavailable"])
        if names & providers:
            raise ValueError("Duplicate provider across input runs")
        providers.update(names)
        seen = set()
        for r in read_log(file):
            name = r["provider"]
            clip = r["clip"]
            x = table[clip]
            if name not in names or (name, clip) in seen or x["sha256"] != r["sha256"]:
                raise ValueError("Duplicate prediction or mismatched audio")
            seen.add((name, clip))
            if r["error"]:
                failures.append(dict(provider=name, clip=clip, error=r["error"]))
                continue
            if clip not in included:
                continue
            meta = r["metadata"]
            ref = references[key(x)] if review else x["reference"]
            all_rows.append(
                dict(
                    provider=name,
                    requested_model=r["requested"],
                    returned_model=r["model"],
                    clip=clip,
                    sha256=r["sha256"],
                    condition=x["condition"],
                    seconds=int(x["seconds"]),
                    song_id=x["song_id"],
                    reference_type="human_reviewed"
                    if review
                    else "annotation_provisional",
                    reference=ref,
                    transcript=r["transcript"],
                    **metrics(ref, r["transcript"]),
                    elapsed_ms=r["elapsed_ms"],
                    inference_ms=meta.get("asr_ms"),
                    remote_ms=meta.get("remote_ms") if not meta.get("cached") else None,
                    attempts=meta["attempts"],
                    cached=bool(meta.get("cached")),
                    estimated_usd=meta.get("estimated_usd"),
                    tokens=meta.get("usage", {}).get("total_tokens")
                    if not meta.get("cached")
                    else None,
                    usage=json.dumps(meta.get("usage", {}), sort_keys=True),
                )
            )
        if len(seen) != len(names) * len(table):
            raise ValueError("Missing predictions")
    for name in providers:
        unavailable.pop(name, None)
    common = included.copy()
    for name in providers:
        common.intersection_update(x["clip"] for x in all_rows if x["provider"] == name)
    scored = [x for x in all_rows if x["clip"] in common]
    if not scored:
        raise ValueError("No matched successful observations")
    return scored, dict(
        inputs=fingerprints,
        unavailable=unavailable,
        failures=failures,
        eligible=len(included),
        paired_n=len(common),
        reviewed_clean_windows=len(references),
        review_sha256=digest(review) if review else None,
        reference_type="human_reviewed" if review else "annotation_provisional",
    )


def figure(summaries, out, provisional):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    from .report import save

    plt.rcParams.update({"pdf.fonttype": 42, "svg.fonttype": "none", "font.size": 9})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    rows = [r for r in summaries if r["seconds"] == "all" and r["condition"] != "all"]
    for ax, measure, label in zip(
        axes, ["wer", "cer"], ["Word error rate", "Character error rate"], strict=True
    ):
        ax.set_title(label, loc="left", weight="bold")
        for j, r in enumerate(rows):
            v = r[measure]
            ax.bar(
                j,
                v,
                width=0.62,
                color="#2D6086" if r["condition"] == "clean" else "#C2642D",
            )
            ax.text(j, v + 0.018, f"{v:.1%}", ha="center", fontsize=9)
        ax.set_xticks(
            range(len(rows)),
            [
                f"{r['provider'].capitalize()}\n"
                + ("Original" if r["condition"] == "clean" else "+5 dB SNR")
                for r in rows
            ],
            fontsize=8,
        )
        ax.set_axisbelow(True)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="y", color="#dce3e8")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_ylim(
        0, max(1.05, max(r[k] for r in rows for k in ("wer", "cer")) + 0.13)
    )
    note = (
        "Provisional • CSD annotations" if provisional else "Human-reviewed references"
    )
    fig.text(
        0.5,
        0.01,
        f"{note}   |   {rows[0]['n']} windows per condition",
        ha="center",
        fontsize=8,
    )
    fig.subplots_adjust(bottom=0.22)
    save(fig, out / "transcription_errors")


def score(folders, out, review=None):
    rows, info = collect(folders, review)
    out.mkdir(exist_ok=False, parents=True)
    write_csv(out / "per_clip.csv", rows)
    write_json(out / "evaluation.json", info)
    groups = []
    for name in sorted({r["provider"] for r in rows}):
        for cond in ["all", "clean", "noise"]:
            for length in ["all", 5, 10, 15]:
                sub = [
                    x
                    for x in rows
                    if x["provider"] == name
                    and cond in ("all", x["condition"])
                    and length in ("all", x["seconds"])
                ]
                if sub:
                    groups.append(
                        dict(
                            provider=name,
                            condition=cond,
                            seconds=length,
                            reference_type=info["reference_type"],
                            **summary(sub),
                        )
                    )
    write_csv(out / "summary.csv", groups)
    figure(groups, out, not review)
    for r in groups:
        if r["seconds"] == "all":
            print(r)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--review", type=Path)
    a = parser.parse_args()
    score(a.runs, a.out, a.review)
