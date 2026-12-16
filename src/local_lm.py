"""Independent, pointwise local language-model comparison on saved candidate pools."""

import argparse
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from .evaluate import make_record, paired
from .fetch import fetch
from .io_utils import (
    append_json,
    digest,
    read_json,
    read_log,
    utc,
    write_csv,
    write_json,
)
from .matching import accept, tune

ROOT = Path(".cache/flan")


def probabilities(logits, yes, no):
    scores = logits[:, 0, [yes, no]].astype(np.float64)
    scores -= scores.max(axis=1, keepdims=True)
    p = np.exp(scores)
    return 100 * p[:, 0] / p.sum(axis=1)


class Flan:
    def __init__(self, config):
        self.cfg = config
        self.tok = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
        self.tok.enable_padding(pad_id=0, pad_token="<pad>")
        self.yes, self.no = [
            self.tok.encode(s, add_special_tokens=False).ids[0] for s in ("yes", "no")
        ]
        if (self.yes, self.no) != (4273, 150):
            raise ValueError("Token IDs changed")
        options = ort.SessionOptions()
        options.intra_op_num_threads = config["threads"]
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.enc, self.dec = [
            ort.InferenceSession(
                str(ROOT / "onnx" / f"{part}_model_quantized.onnx"),
                options,
                providers=["CPUExecutionProvider"],
            )
            for part in ("encoder", "decoder")
        ]

    def score(self, query, pool):
        if not pool:
            return [], 0
        encoded = self.tok.encode_batch(
            [self.cfg["prompt"].format(query=query, passage=x["passage"]) for x in pool]
        )
        tokens = np.array([t.ids for t in encoded], dtype=np.int64)
        mask = np.array([t.attention_mask for t in encoded], dtype=np.int64)
        hidden = self.enc.run(
            ["last_hidden_state"], {"input_ids": tokens, "attention_mask": mask}
        )[0]
        logits = self.dec.run(
            ["logits"],
            {
                "input_ids": np.zeros((len(pool), 1), dtype=np.int64),
                "encoder_attention_mask": mask,
                "encoder_hidden_states": hidden,
            },
        )[0]
        scores = probabilities(logits, self.yes, self.no)
        results = [
            {"song_id": x["song_id"], "score": float(s)}
            for x, s in zip(pool, scores, strict=True)
        ]
        return sorted(results, key=lambda item: -item["score"]), int(mask.sum())


def run(folder):
    cfg = read_json("experiments/flan.json")
    for name, checksum in cfg["weights"].items():
        fetch(
            f"https://huggingface.co/{cfg['model']}/resolve/{cfg['revision']}/{name}",
            ROOT / name,
            checksum,
        )
    base = read_json(folder / "run.json")
    rows = {x["clip"]: x for x in paired(Path(base["asr"]))}
    fuzzy = {
        r["clip"]: r
        for r in read_log(folder / "predictions.jsonl")
        if r["method"] == "fuzzy"
    }
    target = folder / "local_lm"
    target.mkdir(exist_ok=False)
    info = dict(
        started=utc(),
        config=cfg,
        source_sha256=digest(__file__),
        transcript_sha256=base["transcript_sha256"],
        onnxruntime=ort.__version__,
        pools={k: digest(folder / f"{k}_pools.jsonl") for k in ["dev", "test"]},
    )
    start = time.perf_counter()
    model = Flan(cfg)
    info["load_ms"] = 1000 * (time.perf_counter() - start)
    write_json(target / "run.json", info)
    dev = []
    for split in ("dev", "test"):
        for j, rec in enumerate(read_log(folder / f"{split}_pools.jsonl"), 1):
            x = rows[rec["clip"]]
            if x["split"] != split:
                raise ValueError("Unexpected split")
            x["pool"] = rec["pool"]
            start = time.perf_counter()
            scored, tokens = model.score(x["query"], x["pool"])
            if split == "dev":
                dev.append(dict(known=x["known"], song_id=x["song_id"], pool=scored))
                append_json(
                    target / "dev_scores.jsonl", dict(clip=x["clip"], pool=scored)
                )
            else:
                ranked = accept(scored, info["threshold"])
                extra = 1000 * (time.perf_counter() - start)
                meta = dict(
                    scores=scored,
                    tokens=tokens,
                    model=cfg["model"],
                    estimated_usd=0,
                    rerank_ms=extra,
                )
                result = make_record(
                    x, "flan", ranked, fuzzy[x["clip"]]["retrieval_ms"] + extra, meta
                )
                result["pool_hit"] = fuzzy[x["clip"]]["pool_hit"]
                append_json(target / "predictions.jsonl", result)
            if j % 20 == 0:
                print(split, j, flush=True)
        if split == "dev":
            info["threshold"], curve = tune(dev, cfg["thresholds"])
            write_csv(target / "calibration.csv", curve)
            write_json(target / "run.json", info)
    info.update(finished=utc(), predictions_sha256=digest(target / "predictions.jsonl"))
    write_json(target / "run.json", info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    run(parser.parse_args().run)
