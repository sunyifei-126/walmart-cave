"""Named features and typed slates, with separate eligibility and observation masks."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor


def _unique(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise ValueError(f"duplicate JSON key {k}")
        result[k] = v
    return result


def read_schema(path):
    return json.loads(Path(path).read_text(encoding="utf8"), object_pairs_hook=_unique)


def read(path):
    with Path(path).open(encoding="utf8") as stream:
        return [json.loads(line, object_pairs_hook=_unique) for line in stream if line.strip()]


def write(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf8") as stream:
        for row in rows:
            print(json.dumps(row, allow_nan=False), file=stream)


def validate_schema(schema):
    if not isinstance(schema, dict) or set(schema) != {"features", "types"}:
        raise ValueError("schema needs features and types")
    names, types = schema["features"], schema["types"]
    if (
        not isinstance(names, list)
        or not names
        or not isinstance(types, dict)
        or len(types) < 2
    ):
        raise ValueError("need input features and two or more types")
    if not all(isinstance(k, str) and k.strip() for k in [*names, *types]) or len(names) != len(
        set(names)
    ):
        raise ValueError("use unique nonempty names")
    if any(v not in ("binary", "count", "continuous") for v in types.values()):
        raise ValueError("unknown outcome kind")


def number(v, nonnegative=False):
    if (
        type(v) not in (float, int)
        or abs(v) > 1e12
        or not math.isfinite(v)
        or (nonnegative and v < 0)
    ):
        raise ValueError("invalid number or out of range")
    if 0 < abs(v) < 1e-30:
        raise ValueError("value too small for this feature contract")
    return float(v)


@dataclass
class Batch:
    x: Tensor
    labels: Tensor
    values: Tensor
    eligible: Tensor
    observed: Tensor

    def take(self, indices):
        return Batch(
            *(
                a[indices]
                for a in (self.x, self.labels, self.values, self.eligible, self.observed)
            )
        )


def pack(rows, schema, stage, mode):
    """Align every tensor to schema order. Missing labels never become negatives."""
    validate_schema(schema)
    if mode not in ("m", "v") or stage not in ("fit", "calibrate", "evaluate", "predict"):
        raise ValueError("bad mode or stage")
    fields, kinds = schema["features"], schema["types"]
    if not rows:
        raise ValueError("empty input")
    shape = (len(rows), len(kinds))
    x = torch.empty(len(rows), len(fields), dtype=torch.float32)
    labels = torch.zeros(shape, dtype=torch.float32)
    values = torch.zeros_like(labels)
    eligible = torch.zeros(shape, dtype=torch.bool)
    observed = torch.zeros_like(eligible)
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or set(row) != {"features", "candidates"}:
            raise ValueError(f"row {i + 1} requires features and candidates")
        xf, cands = row["features"], row["candidates"]
        if not isinstance(xf, dict) or xf.keys() != set(fields):
            raise ValueError(f"feature mismatch in row {i + 1}")
        if not isinstance(cands, dict) or not cands or not cands.keys() <= kinds.keys():
            raise ValueError(f"invalid candidates in row {i + 1}")
        x[i] = torch.tensor([number(xf[f]) for f in fields], dtype=torch.float32)
        for j, (name, kind) in enumerate(kinds.items()):
            if name not in cands:
                continue
            eligible[i, j] = True
            c = cands[name]
            if not isinstance(c, dict) or set(c) - {"value", "label"}:
                raise ValueError("expected a candidate object with value and/or label")
            require_value = stage == "evaluate" or (stage == "predict" and mode == "m")
            if c.get("value") is not None:
                values[i, j] = number(c["value"], True)
            elif require_value or (
                stage == "fit" and mode == "v" and c.get("label") is not None
            ):
                raise ValueError(f"missing value for {name}")
            if stage == "predict":
                continue
            if c.get("label") is None:
                if stage == "evaluate":
                    raise ValueError("evaluation requires labels for every eligible type")
                continue
            v = number(c["label"], True)
            if (kind == "count" and not v.is_integer()) or (
                kind == "binary" and v not in (0, 1)
            ):
                raise ValueError(f"invalid {kind} label for {name}")
            labels[i, j] = v
            observed[i, j] = True
    if stage != "predict" and not observed.any(1).all():
        raise ValueError("every supervised row needs an observed label")
    return Batch(x, labels, values, eligible, observed)


def fit_stats(data):
    """Only training rows may be used here."""
    count = data.observed.sum(0)
    if (count == 0).any():
        raise ValueError("each type needs observed training examples")
    maximum = data.labels.masked_fill(~data.observed, 0).amax(0)
    positives = ((data.labels > 0) & data.observed).sum(0)
    rate = (positives.float() + 1) / (count.float() + 2)
    scale = data.x.std(dim=0, unbiased=False)
    return {
        "mean": data.x.mean(0),
        "std": torch.where(scale > 1e-6, scale, 1.0),
        "ceiling": torch.where(maximum > 0, maximum, 1.0),
        "alpha": 1 - rate,
    }


def standardize(x, stats):
    return (x - stats["mean"]) / stats["std"]
