"""Repeat a matched comparison across initialization and minibatch seeds."""

import argparse
import statistics
from pathlib import Path

import torch

from cave_rank.data import read, read_schema, write
from cave_rank.ranker import train


def trial(schema, training, validation, test, seed, epochs):
    def report(arm, model, **options):
        return {"arm": arm, "seed": seed, **model.evaluate(test, **options)}

    m, _ = train(training, schema, mode="m", seed=seed, epochs=epochs)
    yield report("CaVE-M", m)
    yield report("M / probability", m, probability_only=True)
    m.calibrate(validation)
    yield report("M / temperature", m)
    for arm, config in [
        ("CaVE-V", {"mode": "v"}),
        ("M / shared gate", {"gate": "shared"}),
        ("M / per-type gate", {"gate": "per-type"}),
        ("M / linear labels", {"transform": "linear"}),
    ]:
        model, _ = train(training, schema, seed=seed, epochs=epochs, **config)
        yield report(arm, model)


def summary(results):
    keys = ["ndcg@2", "vndcg@2", "ev_ratio", "coverage", "gate_js"]
    print("| Model | " + " | ".join(keys) + " |")
    print("| --- |" + " ---: |" * len(keys))
    for arm in dict.fromkeys(r["arm"] for r in results):
        cells = [arm]
        for key in keys:
            values = [r[key] for r in results if r["arm"] == arm]
            if None in values:
                cells.append("n/a")
            else:
                mean = statistics.mean(values)
                sd = statistics.stdev(values) if len(values) > 1 else None
                cells.append(f"{mean:.4f}" if sd is None else f"{mean:.4f} ± {sd:.4f}")
        print("| " + " | ".join(cells) + " |")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--schema", required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[18, 19, 20])
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        p.error("seeds must be distinct")
    torch.set_num_threads(1)
    schema = read_schema(args.schema)
    splits = [read(args.data / (name + ".jsonl")) for name in ("train", "valid", "test")]
    results = [row for seed in args.seeds for row in trial(schema, *splits, seed, args.epochs)]
    write(args.out, results)
    summary(results)
