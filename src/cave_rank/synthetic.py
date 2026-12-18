"""Reproducible slates and a separate equal-prevalence dispersion experiment."""

import math
import random
from pathlib import Path

from .data import write
from .metrics import difference_cv


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def sample(rng):
    visits, basket, recency, affinity = (
        rng.randint(0, 20),
        rng.uniform(5, 70),
        rng.randint(0, 30),
        rng.uniform(-1, 1),
    )
    x = {
        "visits": visits,
        "basket": round(basket, 2),
        "recency": recency,
        "affinity": round(affinity, 3),
    }
    a, b, c, d = (visits - 10) / 6, (x["basket"] - 37.5) / 20, (recency - 15) / 9, x["affinity"]
    logits = [
        0.9 * a - 0.8 * c + 0.7 * d - 1.1,
        1.4 * b - 1.9 * d - 1.4,
        -1.5 * a + 1.4 * d - 0.9,
        1.3 * c - 0.7 * b - 0.2,
    ]
    amounts = [
        1 + int(rng.expovariate(0.5)),
        round(0.1 + rng.lognormvariate(1, 1.3), 2),
        1,
        1 + int(rng.expovariate(0.35)),
    ]
    values = [3.5 + 0.1 * a, 2.0 + 0.2 * b, 1.4, 0.7]
    cands = {}
    for name, logit, y, v in zip(
        ("delivery", "reward", "signup", "orders"), logits, amounts, values, strict=True
    ):
        cands[name] = {"label": y if rng.random() < sigmoid(logit) else 0, "value": round(v, 3)}
    return {"features": x, "candidates": cands}


def generate(out, train=1024, valid=256, test=512, seed=18):
    rng = random.Random(seed)
    sizes = {"train": train, "valid": valid, "test": test}
    for name, n in sizes.items():
        if n < 1:
            raise ValueError("positive split sizes required")
        write(Path(out) / (name + ".jsonl"), (sample(rng) for _ in range(n)))
    return sizes


def dispersion(n=4096, seed=18):
    if n < 2:
        raise ValueError("need two or more observations")
    rng = random.Random(seed)
    # Same event mask in every column. Only the positive outcome resolution varies.
    event = [rng.random() < sigmoid(rng.gauss(-0.45, 1)) for _ in range(n)]
    amounts = [rng.lognormvariate(1.3, 1.15) if on else 0.0 for on in event]
    result = {"rows": n, "positive_rate": sum(event) / n, "types": {}}
    for name, levels in [("binary", 1), ("ordinal3", 2), ("ordinal5", 4), ("continuous", None)]:
        y = amounts if levels is None else [rng.randint(1, levels) if on else 0 for on in event]
        cap = max(y) or 1
        result["types"][name] = {
            "raw_cv": difference_cv(y),
            "scaled_cv": difference_cv([1000 * z for z in y]),
            "log_cv": difference_cv([math.log1p(z) / math.log1p(cap) for z in y]),
        }
    return result
