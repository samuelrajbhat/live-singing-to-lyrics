"""Download only the pinned model and the CSD archive. Verify before use."""

import argparse
from pathlib import Path

import httpx

from .io_utils import digest, read_json

CSD = Path(".cache/CSD.zip")
CSD_URL = "https://zenodo.org/records/4785016/files/CSD.zip?download=1"
CSD_MD5 = "4c586caff29ca05264cf7223cad1b8a2"
MODEL = Path(".cache/base.en")
WEIGHTS = {
    "config.json": "f3bc3821e9fc76a27bae538e11ae5b677dcdd352b4600429ce7951d398569aeb",
    "model.bin": "2a166925539a16005f14ff328359f9b9adb9dc4fb631bb3b227526862e93e2ef",
    "tokenizer.json": "929c5252409436dce1b38a75d1abbcb5e132d170d8e324e4e04ed915fa2d22df",
    "vocabulary.txt": "ff77588746d3a2595d32ab5b69ffd7b95ce2441ac57533cb66fc3eb575a115cf",
}


def fetch(url, path, checksum, algorithm="sha256"):
    if path.exists() and digest(path, algorithm) == checksum:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    pos = part.stat().st_size if part.exists() else 0
    print("Downloading", path, flush=True)
    with httpx.stream(
        "GET",
        url,
        follow_redirects=True,
        timeout=90,
        headers={"Range": f"bytes={pos}-"} if pos else {},
    ) as res:
        res.raise_for_status()
        with part.open("ab" if res.status_code == 206 else "wb") as f:
            for chunk in res.iter_bytes(1024**2):
                f.write(chunk)
    if digest(part, algorithm) != checksum:
        part.unlink()
        raise ValueError(f"Checksum mismatch for {path}")
    part.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-only", action="store_true")
    args = parser.parse_args()
    c = read_json("experiments/study.json")["asr"]
    for name, expected in WEIGHTS.items():
        fetch(
            f"https://huggingface.co/{c['model']}/resolve/{c['revision']}/{name}",
            MODEL / name,
            expected,
        )
    if not args.model_only:
        fetch(CSD_URL, CSD, CSD_MD5, "md5")
    print("All requested files verified.")


if __name__ == "__main__":
    main()
