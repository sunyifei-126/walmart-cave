"""CaVE training, calibration, ranking, retargeting and diagnostics."""

import argparse
import json

import torch

from .data import read, read_schema
from .ranker import Ranker, train
from .synthetic import dispersion, generate


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    sample = commands.add_parser("generate", help="Write three synthetic four-type splits")
    sample.add_argument("--out", required=True)
    for part, n in (("train", 1024), ("valid", 256), ("test", 512)):
        sample.add_argument("--" + part, type=int, default=n)
    study = commands.add_parser(
        "dispersion", help="Compare label gap dispersion at equal positive rates"
    )
    study.add_argument("--rows", type=int, default=4096)
    fit = commands.add_parser("train", help="Fit a CaVE ranker")
    fit.add_argument("--schema", required=True)
    fit.add_argument("--mode", choices=["m", "v"], required=True)
    fit.add_argument(
        "--gate", choices=["conditioned", "shared", "per-type"], default="conditioned"
    )
    fit.add_argument("--transform", choices=["log", "linear"], default="log")
    for key, n in (
        ("epochs", 10),
        ("width", 128),
        ("experts", 4),
        ("embedding", 32),
        ("batch-size", 64),
    ):
        fit.add_argument("--" + key, type=int, default=n)
    for key, v in (("lr", 0.001), ("weight", 0.5), ("gamma", 2.0)):
        fit.add_argument("--" + key, type=float, default=v)
    for p in (sample, study, fit):
        p.add_argument("--seed", type=int, default=18)
    cal = commands.add_parser("calibrate", help="Fit temperatures on validation labels")
    cal.add_argument("--out", required=True)
    pred = commands.add_parser(
        "predict", help="Return eligible candidates sorted by serving score"
    )
    pred.add_argument("--k", type=int)
    pred.add_argument("--explain", action="store_true", help="Include routing probabilities")
    ev = commands.add_parser("evaluate", help="Measure offline quality and exposure")
    ev.add_argument("--bins", action="store_true", help="Include per-type reliability bins")
    for p in (pred, ev):
        g = p.add_mutually_exclusive_group()
        g.add_argument(
            "--scale",
            action="append",
            metavar="TYPE=FACTOR",
            help="Rescale a CaVE-M serving value",
        )
        g.add_argument("--probability-only", action="store_true", help="Rank CaVE-M by p alone")
    for p in (fit, cal, pred, ev):
        p.add_argument("--data", required=True)
        p.add_argument("--checkpoint", required=True)
    return root


def emit(value):
    print(json.dumps(value, ensure_ascii=False, allow_nan=False))


def main(argv=None):
    args = vars(parser().parse_args(argv))
    cmd = args.pop("command")
    torch.set_num_threads(1)
    if cmd == "generate":
        return emit(generate(**args))
    if cmd == "dispersion":
        return emit(dispersion(args["rows"], args["seed"]))
    rows = read(args.pop("data"))
    checkpoint = args.pop("checkpoint")
    if cmd == "train":
        model, log = train(rows, read_schema(args.pop("schema")), **args)
        model.save(checkpoint)
        return emit({"first": log[0], "last": log[-1]})
    model = Ranker.load(checkpoint)
    if cmd == "calibrate":
        temps = model.calibrate(rows)
        model.save(args["out"])
        return emit({"temperature": temps})
    factors = {}
    for value in args.pop("scale") or []:
        key, amount = value.rsplit("=", 1)
        if key in factors:
            raise ValueError("duplicate scale")
        factors[key] = float(amount)
    if cmd == "predict":
        for result in model.predict(rows, scale=factors, **args):
            emit(result)
        return
    bins = args.pop("bins")
    metrics = model.evaluate(rows, scale=factors, **args)
    if not bins:
        for m in metrics["calibration"].values():
            del m["bins"]
    emit(metrics)
