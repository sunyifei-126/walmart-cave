"""Fit, calibrate, save, evaluate and retarget a CaVE ranker."""

import math
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import torch
from torch.nn import functional as F

from .data import fit_stats, number, pack, standardize, validate_schema
from .metrics import order, summarize
from .model import CaVE, Config, Output
from .objectives import objective


def train(
    rows,
    schema,
    *,
    mode="m",
    gate="conditioned",
    width=128,
    experts=4,
    embedding=32,
    epochs=10,
    batch_size=64,
    lr=0.001,
    weight=0.5,
    gamma=2.0,
    transform="log",
    seed=18,
):
    if (
        min(epochs, batch_size) < 1
        or min(weight, gamma) < 0
        or lr <= 0
        or not all(map(math.isfinite, [lr, weight, gamma]))
    ):
        raise ValueError("invalid training settings")
    data = pack(rows, schema, "fit", mode)
    stats = fit_stats(data)
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    config = Config(data.x.size(1), data.labels.size(1), mode, gate, experts, width, embedding)
    model = CaVE(config)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    log = []
    for epoch in range(epochs):
        totals = {"total": 0.0, "listnet": 0.0, "focal": 0.0}
        for idx in torch.randperm(len(rows), generator=rng).split(batch_size):
            chunk = data.take(idx)
            out = model(standardize(chunk.x, stats))
            parts = objective(out, chunk, stats, transform, weight, gamma)
            optimizer.zero_grad(set_to_none=True)
            parts["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            for key, value in parts.items():
                totals[key] += value.item() * len(idx) / len(rows)
        log.append({"epoch": epoch + 1, **totals})
    return Ranker(model, schema, stats), log


def temperatures(logits, labels, mask):
    """Select positive per-type temperatures by validation binary NLL."""
    grid = torch.logspace(-1, 1, 81, dtype=torch.float64)
    result = torch.ones(logits.size(1))
    for j in range(len(result)):
        keep = mask[:, j]
        y = (labels[keep, j] > 0).double()
        if not y.any() or y.all():
            continue
        z = logits[keep, j].double()

        def nll(t, z=z, y=y):
            return F.binary_cross_entropy_with_logits(z / t, y).item()

        # Prefer T=1 if multiple temperatures tie.
        result[j] = min(grid.tolist(), key=lambda t: (nll(t), abs(math.log(t))))
    return result


class Ranker:
    def __init__(self, model, schema, stats, temperature=None):
        validate_schema(schema)
        c = model.config
        if len(schema["features"]) != c.features or len(schema["types"]) != c.types:
            raise ValueError("checkpoint schema and model disagree")
        self.names = list(schema["types"])
        self.schema = deepcopy(schema)
        self.model = model.eval()
        self.stats = stats
        self.temperature = torch.ones(c.types) if temperature is None else temperature
        if (
            self.temperature.shape != (c.types,)
            or not self.temperature.isfinite().all()
            or (self.temperature <= 0).any()
        ):
            raise ValueError("invalid temperature")

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "version": 1,
                "config": asdict(self.model.config),
                "schema": self.schema,
                "weights": self.model.state_dict(),
                "stats": self.stats,
                "temperature": self.temperature,
            },
            path,
        )

    @classmethod
    def load(cls, path):
        state = torch.load(path, weights_only=True, map_location="cpu")
        if state["version"] != 1:
            raise ValueError("unknown checkpoint version")
        model = CaVE(Config(**state["config"]))
        model.load_state_dict(state["weights"])
        return cls(model, state["schema"], state["stats"], state["temperature"])

    @torch.no_grad()
    def forward(self, batch):
        parts = [self.model(standardize(x, self.stats)) for x in batch.x.split(512)]
        utility = None if parts[0].utility is None else torch.cat([o.utility for o in parts])
        return Output(
            torch.cat([o.logits for o in parts]), torch.cat([o.gates for o in parts]), utility
        )

    def calibrate(self, validation):
        data = pack(validation, self.schema, "calibrate", self.model.config.mode)
        self.temperature = temperatures(self.forward(data).logits, data.labels, data.observed)
        return dict(zip(self.names, self.temperature.tolist(), strict=True))

    def score(self, rows, stage, *, scale=None, probability_only=False):
        mode = self.model.config.mode
        if mode == "v" and (scale or probability_only):
            raise ValueError("serving overrides apply only to CaVE-M")
        if scale and probability_only:
            raise ValueError("choose one CaVE-M scoring override")
        # The p-only ablation needs no serving values. Evaluation still requires them.
        contract = "v" if probability_only and stage == "predict" else mode
        batch = pack(rows, self.schema, stage, contract)
        out = self.forward(batch)
        p = out.probabilities(self.temperature)
        values = batch.values.clone()
        for key, amount in (scale or {}).items():
            if key not in self.names:
                raise ValueError(f"unknown type {key}")
            values[:, self.names.index(key)] *= number(amount, True)
        scores = p if probability_only else out.scores(values, self.temperature)
        return batch, out, p, scores

    def predict(self, rows, *, k=None, explain=False, **overrides):
        if k is not None and k < 1:
            raise ValueError("k must be positive")
        batch, out, p, scores = self.score(rows, "predict", **overrides)
        results = []
        for i, indices in enumerate(order(scores, batch.eligible).tolist()):
            ranked = []
            for j in indices[:k]:
                if not batch.eligible[i, j]:
                    continue
                item = {
                    "type": self.names[j],
                    "p": p[i, j].item(),
                    "score": scores[i, j].item(),
                }
                if explain:
                    item["gate"] = out.gates[i, j].tolist()
                ranked.append(item)
            results.append({"ranking": ranked})
        return results

    def evaluate(self, rows, **overrides):
        data, out, p, scores = self.score(rows, "evaluate", **overrides)
        # Compare alternative decisions against unchanged reference values.
        return summarize(scores, p, out.gates, data, self.names)
