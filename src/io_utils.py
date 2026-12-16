"""UTF-8 artifacts shared by collection, scoring and reporting."""

import csv
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path


def utc():
    return datetime.now(UTC).isoformat()


def digest(path, algorithm="sha256"):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def fingerprint(obj):
    data = json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf8",
        newline="\n",
    )
    tmp.replace(path)


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields=None):
    with Path(path).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def append_json(path, row):
    with Path(path).open("a", encoding="utf8") as f:
        f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def read_log(path):
    return [
        json.loads(line) for line in Path(path).read_text(encoding="utf8").splitlines()
    ]


def snapshot(pattern):
    return {
        p.as_posix(): digest(p) for p in sorted(Path(".").glob(pattern)) if p.is_file()
    }
