import random
from pathlib import Path

import pytest
import torch

from cave_rank.data import read_schema
from cave_rank.synthetic import sample

torch.set_num_threads(1)


@pytest.fixture
def schema():
    return read_schema(Path(__file__).resolve().parents[1] / "examples/schema.json")


@pytest.fixture
def rows():
    rng = random.Random(87)
    return [sample(rng) for _ in range(32)]
