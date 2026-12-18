import runpy
from pathlib import Path

import pytest
import torch

from cave_rank.data import fit_stats, pack, read, standardize
from cave_rank.model import CaVE, Config
from cave_rank.objectives import objective


def test_schema_order_and_missing_outcome_gradients(schema, rows):
    c = rows[0]["candidates"]
    del c["delivery"]
    c["reward"]["label"] = None
    batch = pack(rows, schema, "fit", "m")
    assert batch.eligible[0].tolist() == [False, True, True, True]
    assert batch.observed[0].tolist() == [False, False, True, True]
    stats = fit_stats(batch)
    out = CaVE(Config(4, 4))(standardize(batch.x, stats))
    out.logits.retain_grad()
    objective(out, batch, stats)["total"].backward()
    assert (out.logits.grad[0, :2] == 0).all()
    assert (out.logits.grad[0, 2:] != 0).all()
    with pytest.raises(ValueError, match="evaluation"):
        pack(rows, schema, "evaluate", "m")


@pytest.mark.parametrize(
    ("name", "v"),
    [
        ("signup", 2),
        ("delivery", 1.5),
        ("reward", -1),
        ("orders", float("nan")),
        ("signup", True),
    ],
)
def test_bad_labels(name, v, rows, schema):
    rows[0]["candidates"][name]["label"] = v
    with pytest.raises(ValueError):
        pack(rows, schema, "fit", "m")


def test_train_only_statistics_and_constant_features(rows, schema):
    for row in rows:
        row["features"]["visits"] = 9
        row["candidates"]["orders"]["label"] = 0
    rows[-1]["candidates"]["orders"]["label"] = 333
    train = pack(rows[:-1], schema, "fit", "m")
    stats = fit_stats(train)
    assert stats["ceiling"][-1] == 1 and stats["std"][0] == 1
    assert stats["alpha"][-1].item() == pytest.approx(1 - 1 / 33)
    assert (standardize(train.x, stats)[:, 0] == 0).all()
    assert torch.isfinite(standardize(train.x, stats)).all()
    for r in rows:
        del r["candidates"]["delivery"]
    with pytest.raises(ValueError, match="each type"):
        fit_stats(pack(rows, schema, "fit", "m"))


def test_bad_requests(rows, schema, tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"k":1,"k":2}')
    with pytest.raises(ValueError, match="duplicate"):
        read(path)
    rows[0]["candidates"] = {}
    with pytest.raises(ValueError):
        pack(rows, schema, "predict", "m")
    rows[0]["candidates"] = {"unknown": {"value": 0.5}}
    with pytest.raises(ValueError):
        pack(rows, schema, "predict", "m")
    rows[1]["features"]["visits"] = float("inf")
    with pytest.raises(ValueError):
        pack(rows[1:], schema, "predict", "m")


def test_value_requirements(rows, schema):
    for row in rows:
        for cand in row["candidates"].values():
            del cand["value"]
    pack(rows, schema, "fit", "m")
    pack(rows, schema, "predict", "v")
    for stage, mode in [("evaluate", "m"), ("fit", "v"), ("predict", "m")]:
        with pytest.raises(ValueError, match="missing value"):
            pack(rows, schema, stage, mode)


def test_long_form_adapter(tmp_path, schema):
    examples = Path(__file__).resolve().parents[1] / "examples"
    convert = runpy.run_path(str(examples / "from_csv.py"))["convert"]
    path = examples / "slates.csv"
    data = convert(path, schema, "evaluate")
    assert len(data) == 2 and "delivery" not in data[1]["candidates"]
    assert data[1]["candidates"]["reward"] == {"label": 5.5, "value": 2.1}
    duplicate = tmp_path / "dup.csv"
    duplicate.write_text(path.read_text() + path.read_text().splitlines()[1] + "\n")
    with pytest.raises(ValueError, match="duplicate type"):
        convert(duplicate, schema)
