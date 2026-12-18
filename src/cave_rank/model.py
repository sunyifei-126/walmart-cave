"""Shared experts, type-aware routing and per-type output heads."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class Config:
    features: int
    types: int
    mode: str = "m"
    gate: str = "conditioned"
    experts: int = 4
    width: int = 128
    embedding: int = 32

    def __post_init__(self):
        if self.mode not in ("m", "v") or self.gate not in (
            "conditioned",
            "shared",
            "per-type",
        ):
            raise ValueError("unknown scoring mode or gate")
        if min(self.features, self.experts, self.width, self.embedding) < 1 or self.types < 2:
            raise ValueError("invalid dimensions")


@dataclass
class Output:
    logits: Tensor
    gates: Tensor
    utility: Tensor | None

    def probabilities(self, temperature=1.0):
        return (self.logits / temperature).sigmoid()

    def scores(self, values=None, temperature=1.0):
        if self.utility is not None:
            return self.utility
        if values is None or values.shape != self.logits.shape:
            raise ValueError("CaVE-M requires one value per candidate")
        return self.probabilities(temperature) * values


class CaVE(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.config = c = config
        self.experts = nn.ModuleList(
            nn.Sequential(
                nn.Linear(c.features, c.width),
                nn.ReLU(),
                nn.Linear(c.width, c.width),
                nn.ReLU(),
            )
            for _ in range(c.experts)
        )
        if c.gate == "conditioned":
            self.type_embedding = nn.Embedding(c.types, c.embedding)
            self.gate = nn.Linear(c.features + c.embedding, c.experts)
        else:
            outputs = c.experts if c.gate == "shared" else c.types * c.experts
            self.gate = nn.Linear(c.features, outputs)
        self.conversion = nn.ModuleList(nn.Linear(c.width, 1) for _ in range(c.types))
        if c.mode == "v":
            self.utility = nn.ModuleList(
                nn.Sequential(nn.Linear(c.width, c.width), nn.ReLU(), nn.Linear(c.width, 1))
                for _ in range(c.types)
            )

    def routing(self, x):
        b = x.size(0)
        c = self.config
        if c.gate == "conditioned":
            xx = x[:, None, :].expand(-1, c.types, -1)
            ee = self.type_embedding.weight[None].expand(b, -1, -1)
            logits = self.gate(torch.cat((xx, ee), dim=-1))
        elif c.gate == "shared":
            logits = self.gate(x)[:, None, :].expand(-1, c.types, -1)
        else:
            logits = self.gate(x).reshape(b, c.types, c.experts)
        return logits.softmax(dim=-1)

    def forward(self, x):
        # [B,T,K] @ [B,K,H] -> [B,T,H]. Expert evaluation is shared across types.
        gates = self.routing(x)
        pool = torch.stack([expert(x) for expert in self.experts], dim=1)
        h = gates @ pool
        logits = torch.cat([head(h[:, i]) for i, head in enumerate(self.conversion)], dim=1)
        utility = None
        if self.config.mode == "v":
            utility = torch.cat([head(h[:, i]) for i, head in enumerate(self.utility)], dim=1)
        return Output(logits, gates, utility)
