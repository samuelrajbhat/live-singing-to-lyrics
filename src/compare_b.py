"""Compare frozen retrieval runs on their common successful test cases."""

import argparse
from pathlib import Path

from .io_utils import digest, read_json, read_log, write_csv, write_json
from .report import PercentFormatter, np, plt, save
from .statistics import bootstrap, compare, summarize


def join(folders):
    methods = {}
    key = None
    shared = None
    sources = {}
    for folder in folders:
        info = read_json(folder / "run.json")
        file = folder / "predictions.jsonl"
        if (
            digest(file) != info["predictions_sha256"]
            or digest(folder / "test_pools.jsonl") != info["pools_sha256"]
        ):
            raise ValueError("Study log or candidate pool changed")
        identity = (
            info["transcript_sha256"],
            info["pools_sha256"],
            info["parent_hash"],
            info["threshold"],
        )
        records = read_log(file)
        base = [x for x in records if x["method"] != "llm"]
        if key is None:
            key, shared = identity, base
            for method in ("exact", "fuzzy", "wikipedia"):
                methods[method] = [x for x in base if x["method"] == method]
        if key != identity or base != shared:
            raise ValueError("Runs are not paired")
        name = info["gateway"]["model"]
        if name in methods:
            raise ValueError("Duplicate reranker")
        if info.get("unavailable"):
            raise ValueError("Reranking did not run")
        methods[name] = [x for x in records if x["method"] == "llm"]
        sources[name] = dict(
            folder=folder.as_posix(), sha256=info["predictions_sha256"]
        )
    expected = {x["clip"] for x in methods["fuzzy"]}
    for group in methods.values():
        if len(group) != len(expected) or {x["clip"] for x in group} != expected:
            raise ValueError("Duplicate or missing rows")
    return methods, sources, info["configuration"]


def render(rows, out):
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "svg.fonttype": "none"})
    colors = ["#415773", "#007967", "#BA571E", "#4D489E", "#855487"]
    fig, ax = plt.subplots(figsize=(7.2, 3.15))
    for pos, r in enumerate(rows):
        value = r["top1"]
        y = len(rows) - pos - 1
        color = colors[pos % len(colors)]
        ax.plot(
            [r["low"], r["high"]], [y, y], color=color, lw=2.7, solid_capstyle="round"
        )
        ax.plot(value, y, "o", color=color, mec="white", ms=8)
        ax.text(
            1.03, y, f"{value:.1%}", va="center", transform=ax.get_yaxis_transform()
        )
    ax.set_yticks(list(reversed(range(len(rows)))), [r["method"] for r in rows])
    ax.set_xticks(np.arange(0, 1.01, 0.2))
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set(xlim=(0, 1), ylim=(-0.55, len(rows) - 0.45))
    ax.set_title(
        "Song identification on shared Whisper transcripts",
        loc="left",
        pad=13,
        fontweight="bold",
    )
    ax.grid(axis="x", color="#DCE4EA")
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=7)
    ax.set_xlabel(
        f"Top-1 accuracy on {rows[0]['known_n']} paired windows  •  95% song bootstrap intervals",
        labelpad=10,
    )
    save(fig, out / "retrieval")


def run(folders, out):
    methods, sources, cfg = join(folders)
    out.mkdir(parents=True, exist_ok=False)
    seed, n = cfg["bootstrap_seed"], cfg["bootstrap_n"]
    failed = {x["clip"] for rows in methods.values() for x in rows if x["error"]}
    shared = {
        m: [x for x in rows if x["clip"] not in failed] for m, rows in methods.items()
    }
    full = []
    matched = []
    pairs = []
    conditions = []
    for name, rows in methods.items():
        sample = shared[name]
        if not any(x["known"] for x in sample):
            raise ValueError("No common known queries")
        lo, hi = bootstrap(
            [(x["song_id"], x["top1"]) for x in sample if x["known"]], seed, n
        )
        matched.append(dict(method=name, **summarize(sample), low=lo, high=hi))
        stats = summarize(rows)
        full.append(
            dict(
                method=name,
                **stats,
                delivered_top1=stats["correct"] / sum(x["known"] for x in rows),
                unpriced_attempt_rows=sum(
                    x["estimated_usd"] is None and x["attempts"] > 0 for x in rows
                ),
                reported_usd=sum(x["estimated_usd"] or 0 for x in rows),
                prompt_tokens=sum(
                    x["metadata"].get("usage", {}).get("prompt_tokens", 0)
                    for x in rows
                    if not x["cached"]
                ),
                completion_tokens=sum(
                    x["metadata"].get("usage", {}).get("completion_tokens", 0)
                    for x in rows
                    if not x["cached"]
                ),
            )
        )
        for condition in ("noise", "clean"):
            for s in (5, 10, 15):
                group = [
                    x
                    for x in sample
                    if x["seconds"] == s and x["condition"] == condition
                ]
                conditions.append(
                    dict(
                        method=name, condition=condition, seconds=s, **summarize(group)
                    )
                )
        if name != "fuzzy":
            pairs.append(
                dict(
                    method=name,
                    baseline="fuzzy",
                    **compare(shared["fuzzy"], sample, seed, n),
                )
            )
    write_csv(out / "all_requests.csv", full)
    write_csv(out / "common.csv", matched)
    write_csv(out / "conditions.csv", conditions)
    write_csv(out / "paired.csv", pairs)
    write_json(
        out / "comparison.json",
        dict(runs=sources, excluded_clips=sorted(failed), bootstrap_seed=seed, draws=n),
    )
    render(matched, out)
    lines = [
        "# Experiment B on shared decisions",
        "",
        f"Every method has the same {matched[0]['known_n']} known and {matched[0]['unknown_n']} unknown windows. API failures are tracked separately in all_requests.csv.",
        "",
        "Method | Top-1 | Top-3 | Unknown rejection | Median retrieval (ms) | p95 (ms)",
        "--- | ---: | ---: | ---: | ---: | ---:",
    ]

    def latency(v):
        return f"{v:.3f}" if v is not None else "—"

    for r in matched:
        lines.append(
            f"{r['method']} | {r['top1']:.1%} | {r['top3']:.1%} | {r['rejection']:.1%} | {latency(r['retrieval_ms_p50'])} | {latency(r['retrieval_ms_p95'])}"
        )
    (out / "tables.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.folders, args.out)
