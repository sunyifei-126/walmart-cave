import copy
import json
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from cave_rank.cli import main
from cave_rank.ranker import Ranker, temperatures, train


@pytest.mark.parametrize("mode", ["m", "v"])
def test_reload_permutation_single_vs_batch(mode, rows, schema, tmp_path):
    ranker, log = train(rows, schema, mode=mode, epochs=2, width=12, batch_size=7)
    assert len(log) == 2
    ranker.calibrate(rows[:10])
    path = tmp_path / "model.pt"
    ranker.save(path)
    restored = Ranker.load(path)
    data = copy.deepcopy(rows[10:])
    expected = ranker.predict(data, explain=True)
    assert restored.predict(data, explain=True) == expected
    for row in data:
        row["features"] = dict(reversed(list(row["features"].items())))
        row["candidates"] = dict(reversed(list(row["candidates"].items())))
        for cand in row["candidates"].values():
            del cand["label"]
            if mode == "v":
                del cand["value"]
    assert restored.predict(data, explain=True) == expected
    one = restored.predict(data[:1], explain=True)[0]["ranking"]
    for item, ref in zip(one, expected[0]["ranking"], strict=True):
        assert item["type"] == ref["type"]
        assert item["score"] == pytest.approx(ref["score"], abs=1e-6)
        assert item["p"] == pytest.approx(ref["p"])
        assert 0 <= item["p"] <= 1
        assert sum(item["gate"]) == pytest.approx(1)
    if mode == "v":
        with pytest.raises(ValueError):
            restored.predict(data, scale={"reward": 4})


def test_training_schema_snapshot(rows, schema):
    ranker, _ = train(rows, schema, width=8, epochs=1)
    prediction = ranker.predict(rows)
    schema["features"].reverse()
    schema["types"].clear()
    assert ranker.predict(rows) == prediction


def test_frozen_swap_and_eligibility(schema, rows):
    model, _ = train(rows, schema, width=8, epochs=1)
    query = copy.deepcopy(rows[:1])
    del query[0]["candidates"]["signup"]
    a = model.predict(query)[0]["ranking"]
    b = model.predict(query, scale={"orders": 1000})[0]["ranking"]
    assert len(b) == 3 and b[0]["type"] == "orders"
    assert {d["type"]: d["p"] for d in a} == {d["type"]: d["p"] for d in b}
    assert all(d["type"] != "signup" for d in b)
    assert model.predict(query)[0]["ranking"] == a
    with pytest.raises(ValueError):
        model.predict(query, scale={"missing": 2})
    with pytest.raises(ValueError):
        model.predict(query, scale={"delivery": -1})
    with pytest.raises(ValueError):
        model.predict(query, scale={"orders": 3}, probability_only=True)


def test_calibration_uses_observed_validation_labels():
    z = torch.tensor([[-5.0, -20.0], [8.0, 5.0], [5.0, 2.0], [-200.0, 9.0]])
    labels = torch.tensor([[0.0, 1.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]])
    mask = torch.ones_like(z, dtype=torch.bool)
    mask[-1] = False
    t = temperatures(z, labels, mask)
    assert t[0] > 1 and t[1] == 1
    assert F.binary_cross_entropy_with_logits(
        (z / t)[mask], labels[mask]
    ) < F.binary_cross_entropy_with_logits(z[mask], labels[mask])
    assert torch.equal(t, temperatures(z[:-1], labels[:-1], mask[:-1]))


def test_cli(tmp_path, capsys):
    examples = Path(__file__).resolve().parents[1] / "examples"

    def run(*args):
        main([str(a) for a in args])
        return [json.loads(line) for line in capsys.readouterr().out.splitlines()]

    run("generate", "--out", tmp_path, "--train", 64, "--test", 9, "--valid", 27)
    pt = tmp_path / "m.pt"
    cal = tmp_path / "cal.pt"
    run(
        "train",
        "--mode",
        "m",
        "--epochs",
        1,
        "--schema",
        examples / "schema.json",
        "--data",
        tmp_path / "train.jsonl",
        "--checkpoint",
        pt,
    )
    temps = run(
        "calibrate", "--checkpoint", pt, "--out", cal, "--data", tmp_path / "valid.jsonl"
    )
    assert len(temps[0]["temperature"]) == 4
    pred = run(
        "predict",
        "--checkpoint",
        cal,
        "--data",
        examples / "requests.jsonl",
        "--scale",
        "reward=3",
        "--k",
        2,
    )
    assert len(pred) == 2 and len(pred[0]["ranking"]) == 2
    report = run("evaluate", "--checkpoint", cal, "--data", tmp_path / "test.jsonl", "--bins")[
        0
    ]
    assert report["requests"] == 9 and report["calibration"]["signup"]["bins"]
    assert run("dispersion", "--rows", 64)[0]["types"]["binary"]["raw_cv"] == 0
