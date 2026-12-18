import itertools
import math
import statistics

import pytest
import torch

from cave_rank.data import Batch
from cave_rank.metrics import auc, calibration, difference_cv, gate_js, ndcg, order, summarize
from cave_rank.synthetic import dispersion


def test_exact_gap_moments_including_ties():
    y = [1, 1, 0, 2, 0, 1, 0.25, 8.5]
    gaps = [abs(a - b) for a, b in itertools.combinations(y, 2) if a != b]
    assert difference_cv(y) == pytest.approx(statistics.pstdev(gaps) / statistics.mean(gaps))
    assert difference_cv([1, 1]) is None
    results = dispersion(500)["types"]
    for m in results.values():
        assert m["raw_cv"] == pytest.approx(m["scaled_cv"])
    assert results["binary"]["raw_cv"] == 0
    assert results["continuous"]["raw_cv"] > results["continuous"]["log_cv"]


def test_auc_ties_and_bin_edges():
    scores = torch.tensor([0.0, 0.5, 0.5, 1.0])
    events = torch.tensor([False, True, False, True])
    assert auc(scores, events) == pytest.approx(0.875)
    report = calibration(scores, events)
    assert report["ece"] == 0.0
    assert [b["bin"] for b in report["bins"]] == [0, 5, 9]
    assert auc(scores, scores >= 0) is None
    assert calibration(scores[:0], events[:0])["ece"] is None


def test_order_and_discount():
    scores = torch.tensor([[1.0, 1.0, 3.0], [2.0, 3.0, 4.0]])
    eligible = torch.tensor([[True, True, False], [True, True, True]])
    indices = order(scores, eligible)
    assert indices.tolist() == [[0, 1, 2], [2, 1, 0]]
    gain = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    score, n = ndcg(gain, indices)
    assert n == 1 and score == pytest.approx(1 / math.log2(3))
    assert ndcg(gain * 0, indices) == (None, 0)


def test_gate_js_masks_and_disjoint_support():
    g = torch.tensor([[[1.0, 0.0], [0.0, 1.0]], [[0.2, 0.8], [0.2, 0.8]]])
    eligible = torch.tensor([[True, True], [True, True]])
    assert gate_js(g, eligible) == pytest.approx(math.log(2) / 2)
    eligible[0, 0] = False
    assert gate_js(g, eligible) == 0
    eligible[1, 1] = False
    assert gate_js(g, eligible) is None


def test_ev_uses_heldout_rates_coverage_uses_all_requests():
    eligible = torch.tensor([[True, True], [True, True], [True, False]])
    y = torch.tensor([[1.0, 1.0], [0.0, 1.0], [0.0, 0.0]])
    v = torch.tensor([[6.0, 1.0], [3.0, 4.0], [12.0, 0.0]])
    b = Batch(torch.ones(3, 1), y, v, eligible, eligible.clone())
    g = torch.ones(3, 2, 2) / 2
    s = torch.tensor([[0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    m = summarize(s, s, g, b, ["a", "b"])
    # Held-out rates are 1/3 and 1. Chosen values 1,1,4 vs oracle 2,4,4.
    assert m["ev_ratio"] == pytest.approx(0.6)
    assert m["ndcg_rows"] == m["vndcg_rows"] == 2
    assert m["coverage"] == pytest.approx(4 / 9)
    assert m["top1_share"] == {"a": 2 / 3, "b": 1 / 3}
    b.labels.zero_()
    m = summarize(s, s, g, b, ["a", "b"])
    assert m["ev_ratio"] is None and m["ndcg@2"] is None
