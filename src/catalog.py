"""Extract only model metadata from the supplied team export. No account fields."""

import argparse
import re
from pathlib import Path

from .io_utils import digest, write_json


def parse(path):
    rows = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        m = re.fullmatch(
            r"([\w.:-]+) \| (\S+) \| \$([\d.]+) \| \$([\d.]+)", line.strip()
        )
        if m:
            name, provider, in_price, out_price = m.groups()
            if name in rows:
                raise ValueError("Duplicate model alias")
            rows[name] = dict(
                provider_identifier=provider,
                input_usd=float(in_price),
                output_usd=float(out_price),
            )
    if not rows:
        raise ValueError("No model rows in export")
    return dict(source_file=path.name, source_sha256=digest(path), models=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    if a.output.exists():
        parser.error("Choose a new snapshot file")
    write_json(a.output, parse(a.input))
