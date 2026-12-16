"""Offline report generator. Never queries models or search engines."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

from .diagnostics import diagnostics
from .io_utils import digest, read_json, read_log, snapshot, write_csv, write_json
from .statistics import bootstrap, compare, pooled_wer, summarize, wer_bin

STYLE = {
    "exact": ("Exact", "#35475D", "s"),
    "fuzzy": ("Fuzzy", "#00796F", "o"),
    "wikipedia": ("Wikipedia", "#C75414", "^"),
    "llm": ("UMN reranking", "#82499C", "D"),
    "flan": ("FLAN-T5", "#885899", "D"),
    "umn_web": ("UMN search", "#2274B5", "P"),
}
LENGTHS = [5, 10, 15]


def save(fig, path):
    for ext in ("svg", "png", "pdf"):
        fig.savefig(
            path.with_suffix("." + ext),
            dpi=320,
            bbox_inches="tight",
            metadata={"Creator": "CSCI 5511 • Live Singing to Lyrics"},
        )
    plt.close(fig)


def axis(ax, title):
    ax.set_title(title, loc="left", fontweight="bold", pad=9)
    ax.grid(axis="y", color="#DDE4E8", linewidth=0.65)
    ax.set_axisbelow(True)
    ax.spines[["left", "top", "right"]].set_visible(False)
    ax.spines["bottom"].set_color("#ADBCC6")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.tick_params(length=0, pad=5)
    ax.set_yticks(np.arange(0, 1.01, 0.25))
    ax.set_ylim(-0.025, 1.035)


def figures(methods, summary, conditions, out):
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "text.color": "#162F45",
            "axes.labelcolor": "#243D50",
            "xtick.color": "#294055",
            "ytick.color": "#294055",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "csci5511",
        }
    )
    good = [k for k in methods if summary[k]["known_n"]]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.25), sharey=True)
    for ax, noise, title in zip(
        axes,
        ["clean", "noise"],
        ["A   Original vocal", "B   White noise at +5 dB SNR"],
        strict=True,
    ):
        axis(ax, title)
        for method in good:
            name, color, mark = STYLE[method]
            vals = [
                next(
                    x["top1"]
                    for x in conditions
                    if x["method"] == method
                    and x["seconds"] == s
                    and x["condition"] == noise
                )
                for s in LENGTHS
            ]
            ax.plot(
                LENGTHS,
                vals,
                marker=mark,
                color=color,
                label=name,
                lw=1.8,
                ms=5.7,
                markeredgecolor="white",
                markeredgewidth=0.55,
            )
        ax.set_xticks(LENGTHS, ["5 s", "10 s", "15 s"])
        ax.set_xlim(4, 16)
    axes[0].set_ylabel("Top-1 accuracy")
    fig.subplots_adjust(bottom=0.21, wspace=0.15)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=len(good),
        frameon=False,
    )
    save(fig, out / "accuracy")

    fig, axes = plt.subplots(
        1, 2, figsize=(7.2, 3.25), gridspec_kw={"width_ratios": [1, 1.16]}
    )
    ax = axes[0]
    axis(ax, "A   Word error rate")
    for cond, label, col, dx in [
        ("clean", "Original", "#356391", -0.17),
        ("noise", "+5 dB SNR", "#CC6B38", 0.17),
    ]:
        vals = [
            next(
                x["known_wer"]
                for x in conditions
                if x["method"] == "exact"
                and x["seconds"] == s
                and x["condition"] == cond
            )
            for s in LENGTHS
        ]
        ax.bar(np.arange(3) + dx, vals, width=0.31, color=col, label=label)
        for i, v in enumerate(vals):
            ax.text(i + dx, v + 0.025, f"{v:.0%}", ha="center", fontsize=8)
        if max(vals) > 0.85:
            ax.set_ylim(0, max(vals) + 0.2)
    ax.set_xticks(range(3), ["5 s", "10 s", "15 s"])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False, ncol=2)
    ax = axes[1]
    axis(ax, "B   Top-1 by transcript WER")
    bands = ["zero", "(0,.25]", "(.25,.5]", ">.5"]
    for method in good:
        name, color, mark = STYLE[method]
        vals = [
            summarize(
                [x for x in methods[method] if x["known"] and wer_bin(x["wer"]) == b]
            )["top1"]
            for b in bands
        ]
        ax.plot(
            range(4),
            vals,
            marker=mark,
            color=color,
            label=name,
            lw=1.6,
            ms=5.5,
            markeredgecolor="white",
            markeredgewidth=0.5,
        )
    counts = [
        sum(x["known"] and wer_bin(x["wer"]) == b for x in methods["exact"])
        for b in bands
    ]
    ax.set_xticks(
        range(4),
        [
            f"{label}\n(n={n})"
            for label, n in zip(["0", ">0–25%", ">25–50%", ">50%"], counts, strict=True)
        ],
        fontsize=8,
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.19),
        ncol=min(2, len(good)),
        fontsize=8,
        frameon=False,
        handlelength=1.4,
        columnspacing=0.8,
    )
    fig.subplots_adjust(bottom=0.26, wspace=0.31)
    save(fig, out / "transcription")

    fig, ax = plt.subplots(figsize=(7.2, 1.25 + 0.44 * len(good)))
    series = [("Whisper", summary["exact"], "asr_ms", "#536689")] + [
        (STYLE[k][0], summary[k], "retrieval_ms", STYLE[k][1])
        for k in good
        if summary[k]["timed_n"]
    ]
    ax.set_title("Stage latency per window", loc="left", fontweight="bold", pad=11)
    ax.set_xscale("log")
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#DDE4E8")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    labels = []
    for j, (label, item, field, col) in enumerate(series):
        med = item[field + "_p50"]
        high = item[field + "_p95"]
        labels.append(label)
        ax.plot([med, high], [j, j], color=col, lw=2.3)
        ax.plot(med, j, "o", color=col, ms=6)
        ax.plot(high, j, "|", color=col, ms=11, mew=2)
        ax.text(
            1.025,
            j,
            f"{med:.3f}  /  {high:.3f}" if high < 1 else f"{med:,.1f}  /  {high:,.1f}",
            transform=ax.get_yaxis_transform(),
            va="center",
            fontsize=8.5,
        )
    ax.text(
        1.025, 1.05, "p50  /  p95", transform=ax.transAxes, weight="bold", fontsize=8.5
    )
    ax.set_yticks(range(len(series)), labels)
    ax.set_ylim(len(series) - 0.52, -0.54)
    ax.set_xlabel("Milliseconds (log scale)")
    save(fig, out / "latency")


def tables(summary, paired_results, out):
    def pc(v):
        return "—" if v is None else f"{v:.1%}"

    def ms(v):
        return "—" if v is None else f"{v:.3f}"

    headers = [
        "Method",
        "Known n",
        "Top-1",
        "Top-3",
        "Unknown n",
        "Rejection",
        "Retrieval p50 (ms)",
        "p95 (ms)",
        "Errors",
    ]
    data = []
    for k, row in summary.items():
        data.append(
            [
                STYLE[k][0],
                str(row["known_n"]),
                pc(row["top1"]),
                pc(row["top3"]),
                str(row["unknown_n"]),
                pc(row["rejection"]),
                ms(row["retrieval_ms_p50"]),
                ms(row["retrieval_ms_p95"]),
                str(row["errors"]),
            ]
        )
    lines = [
        "# Test performance",
        "",
        " | ".join(headers),
        " | ".join(["---"] + ["---:"] * (len(headers) - 1)),
    ]
    lines += [" | ".join(r) for r in data]
    lines += [
        "",
        "Valid predictions include abstentions. Errors are excluded. Cached remote lookups do not enter retrieval timings.",
        "",
        "## Paired top-1 differences",
        "",
    ]
    for r in paired_results:
        if r["paired_n"]:
            lines.append(
                f"- {r['comparison']} over {r['paired_n']} clips. Difference {100 * r['difference']:+.1f} percentage points, 95% song bootstrap interval [{100 * r['low']:+.1f}, {100 * r['high']:+.1f}]."
            )
    (out / "tables.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    tex = [r"\begin{tabular}{lrrrrrrrr}", r"\toprule"]
    for i, row in enumerate([headers] + data):
        tex.append(" & ".join(row).replace("%", r"\%") + r" \\")
        if not i:
            tex.append(r"\midrule")
    (out / "tables.tex").write_text(
        "\n".join(tex + [r"\bottomrule", r"\end{tabular}"]) + "\n", encoding="utf8"
    )


def generate(run):
    info = read_json(run / "run.json")
    if info.get("predictions_sha256") != digest(run / "predictions.jsonl"):
        raise ValueError("Unfinished or changed predictions")
    rows = read_log(run / "predictions.jsonl")
    if (run / "web_recovery.json").exists():
        recovery = read_json(run / "web_recovery.json")
        if recovery["parent"] != info["predictions_sha256"]:
            raise ValueError("Invalid parent for recovered results")
        rows = [
            recovery["replacements"].get(x["clip"], x)
            if x["method"] == "wikipedia" and x["status"] == "error"
            else x
            for x in rows
        ]
    local = run / "local_lm"
    if local.exists():
        aux = read_json(local / "run.json")
        if (
            aux.get("predictions_sha256") != digest(local / "predictions.jsonl")
            or aux["transcript_sha256"] != info["transcript_sha256"]
            or any(
                digest(run / f"{k}_pools.jsonl") != v for k, v in aux["pools"].items()
            )
        ):
            raise ValueError("Incomplete or unpaired local reranking")
        rows.extend(read_log(local / "predictions.jsonl"))
        info["requested"].append("flan")
    methods = {
        m: [x for x in rows if x["method"] == m]
        for m in info["requested"]
        if m not in info.get("unavailable", {})
    }
    seed, n = (info["configuration"][k] for k in ("bootstrap_seed", "bootstrap_n"))
    summary = {}
    by_condition = []
    by_error = []
    pairs = []
    clips = {x["clip"] for x in methods["exact"]}
    for m, group in methods.items():
        if len(group) != info["test_count"] or {x["clip"] for x in group} != clips:
            raise ValueError("Unpaired outputs")
        values = [(x["song_id"], x["top1"]) for x in group if x["top1"] is not None]
        lo, hi = bootstrap(values, seed, n)
        summary[m] = dict(method=m, **summarize(group), low=lo, high=hi)
        for s in LENGTHS:
            for condition in ("clean", "noise"):
                subset = [
                    x
                    for x in group
                    if x["seconds"] == s and x["condition"] == condition
                ]
                by_condition.append(
                    dict(method=m, seconds=s, condition=condition, **summarize(subset))
                )
        for b in ["zero", "(0,.25]", "(.25,.5]", ">.5"]:
            by_error.append(
                dict(
                    method=m,
                    band=b,
                    **summarize([x for x in group if wer_bin(x["wer"]) == b]),
                )
            )
        if m != "exact":
            baseline = "fuzzy" if m in ("llm", "flan") else "exact"
            pairs.append(
                dict(
                    comparison=f"{m} minus {baseline}",
                    **compare(methods[baseline], group, seed, n),
                )
            )
    flat = []
    for x in rows:
        rec = {k: v for k, v in x.items() if k not in ("ranking", "metadata")}
        rec["ranking"] = " ".join(x["ranking"])
        rec["metadata"] = json.dumps(x["metadata"], ensure_ascii=False)
        flat.append(rec)
    failures = [
        x
        for x in flat
        if x["top1"] == 0 or x["rejected"] == 0 or x["status"] == "error"
    ]
    write_csv(run / "per_clip.csv", flat)
    write_csv(run / "failures.csv", failures, fields=list(flat[0]))
    write_csv(run / "summary.csv", list(summary.values()))
    write_csv(run / "conditions.csv", by_condition)
    write_csv(run / "wer_bands.csv", by_error)
    write_csv(run / "paired.csv", pairs)
    write_json(
        run / "metrics.json",
        dict(
            overall_wer=pooled_wer(methods["exact"]),
            methods=summary,
            comparisons=pairs,
            analysis_source=snapshot("src/*.py"),
        ),
    )
    diagnostics(run, methods)
    tables(summary, pairs, run)
    if info.get("unavailable"):
        with (run / "tables.md").open("a", encoding="utf8") as table:
            table.write("\n## Unavailable methods\n\n")
            for method, reason in info["unavailable"].items():
                identifier = (
                    info.get("gateway", {}).get("model", method)
                    if method == "llm"
                    else method
                )
                table.write(
                    f"- {identifier} was excluded. {reason}. No predictions were scored.\n"
                )
    out = run / "figures"
    out.mkdir(exist_ok=True)
    figures(methods, summary, by_condition, out)
    print((run / "tables.md").read_text(encoding="utf8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    generate(parser.parse_args().run)
