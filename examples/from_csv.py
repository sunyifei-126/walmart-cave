"""Convert long-form slates with one row per eligible conversion type."""

import argparse
import csv
from pathlib import Path

from cave_rank.data import pack, read_schema, validate_schema, write


def convert(path, schema, stage="fit", mode="m"):
    validate_schema(schema)
    fields = schema["features"]
    fixed = {"request", "type", "label", "value"}
    if fixed.intersection(fields):
        raise ValueError("feature collides with a reserved CSV column")
    requests = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames or []
        if set(header) != fixed.union(fields) or len(header) != len(set(header)):
            raise ValueError("expected request, type, label, value and schema features")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError("ragged CSV input")
            key, name = row["request"].strip(), row["type"].strip()
            if not key:
                raise ValueError("empty request key")
            x = {k: float(row[k]) for k in fields}
            record = requests.setdefault(key, {"features": x, "candidates": {}})
            if record["features"] != x:
                raise ValueError("features changed within a request")
            if name in record["candidates"]:
                raise ValueError("duplicate type within a request")
            record["candidates"][name] = {
                k: float(row[k]) for k in ("label", "value") if row[k].strip()
            }
    rows = list(requests.values())
    pack(rows, schema, stage, mode)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--schema", required=True)
    parser.add_argument(
        "--stage", choices=["fit", "calibrate", "predict", "evaluate"], default="fit"
    )
    parser.add_argument("--mode", choices=["m", "v"], default="m")
    args = parser.parse_args()
    write(args.output, convert(args.input, read_schema(args.schema), args.stage, args.mode))
