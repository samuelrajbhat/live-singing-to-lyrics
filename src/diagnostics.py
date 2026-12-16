"""Separate ranking quality from rejection and decompose transcription error."""

from .io_utils import read_log, write_csv
from .statistics import pct, pooled_wer


def diagnostics(run, methods):
    base = methods["exact"]
    asr = []
    for group in ("known", "unknown", "all"):
        for cond in ("clean", "noise", "all"):
            rows = [
                x
                for x in base
                if (group == "all" or x["known"] == (group == "known"))
                and cond in ("all", x["condition"])
            ]
            asr.append(
                dict(
                    group=group,
                    condition=cond,
                    n=len(rows),
                    wer=pooled_wer(rows),
                    median_clip_wer=pct([x["wer"] for x in rows], 50),
                    over_100=sum(x["wer"] > 1 for x in rows),
                    **{k: sum(x[k] for x in rows) for k in "SDIN"},
                )
            )
    write_csv(run / "asr_summary.csv", asr)
    pools = {x["clip"]: x["pool"] for x in read_log(run / "test_pools.jsonl")}
    results = []
    for name in ("fuzzy", "flan"):
        if name not in methods:
            continue
        sample = methods[name]
        known = [x for x in sample if x["known"]]
        unknown = [x for x in sample if not x["known"]]

        def ranking(x, method=name):
            items = pools[x["clip"]] if method == "fuzzy" else x["metadata"]["scores"]
            return [p["song_id"] for p in items]

        results.append(
            dict(
                method=name,
                known_n=len(known),
                unknown_n=len(unknown),
                no_gate_correct=sum(x["song_id"] in ranking(x)[:1] for x in known),
                no_gate_top3=sum(x["song_id"] in ranking(x)[:3] for x in known),
                no_gate_rejected=sum(not ranking(x) for x in unknown),
                available=sum(x["song_id"] in ranking(x) for x in known),
                lost_to_gate=sum(
                    not x["ranking"] and x["song_id"] in ranking(x)[:1] for x in known
                ),
                gated_top1=sum(x["top1"] for x in known),
            )
        )
    write_csv(run / "ablation.csv", results)
    lat = []
    for name, sample in methods.items():
        for length in [5, 10, 15]:
            eligible = [
                x
                for x in sample
                if x["seconds"] == length
                and x["processing_ms"] is not None
                and x["status"] != "error"
            ]
            times = [x["processing_ms"] for x in eligible]
            lat.append(
                dict(
                    method=name,
                    window_s=length,
                    timed_n=len(times),
                    processing_p50_ms=pct(times, 50),
                    processing_p95_ms=pct(times, 95),
                    projected_with_capture_p50_ms=pct(
                        [t + length * 1000 for t in times], 50
                    ),
                    projected_with_capture_p95_ms=pct(
                        [t + length * 1000 for t in times], 95
                    ),
                )
            )
    write_csv(run / "latency_by_window.csv", lat)
