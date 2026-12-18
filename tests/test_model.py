import math

import pytest
import torch
from torch.nn import functional as F

from cave_rank.data import fit_stats, pack, standardize
from cave_rank.model import CaVE, Config, Output
from cave_rank.objectives import focal, gains, listnet, objective


@pytest.mark.parametrize("mode", ["m", "v"])
def test_explicit_routing_and_gradient_paths(mode, rows, schema):
    torch.manual_seed(9)
    data = pack(rows, schema, "fit", mode)
    stats = fit_stats(data)
    model = CaVE(Config(4, 4, mode=mode, width=16, experts=3, embedding=5))
    x = standardize(data.x, stats)
    out = model(x)
    assert out.gates.shape == (32, 4, 3)
    assert out.logits.shape == (32, 4)
    assert (out.utility is None) == (mode == "m")
    assert torch.allclose(out.gates.sum(-1), torch.ones(32, 4))
    assert not torch.allclose(out.gates[:, 0], out.gates[:, 1])
    # Manual loop validates softmax and reduction axes independently of batched matmul.
    for j in range(4):
        e = model.type_embedding.weight[j].expand(len(rows), -1)
        w = model.gate(torch.cat([x, e], 1)).softmax(-1)
        rep = sum(w[:, k : k + 1] * expert(x) for k, expert in enumerate(model.experts))
        torch.testing.assert_close(out.logits[:, j], model.conversion[j](rep).flatten())
    losses = objective(out, data, stats)
    losses["total"].backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0, name


def test_shared_gate_identity_and_per_type_shape():
    torch.manual_seed(7)
    x = torch.randn(3, 2)
    for gate in ("shared", "per-type"):
        model = CaVE(Config(2, 5, gate=gate))
        g = model.routing(x)
        assert g.shape == (3, 5, 4)
        assert torch.equal(g[:, 0], g[:, 4]) == (gate == "shared")


def test_ceiling_and_monotonicity():
    y = torch.tensor([[0.0, 1.0, 2.0, 10.0, 20.0]])
    ceiling = torch.full((5,), 10.0)
    x = gains(y, ceiling)
    assert x[0, 0] == 0 and x[0, -1] == x[0, -2] == 1
    assert 0.1 < x[0, 1] < x[0, 2]
    torch.testing.assert_close(
        gains(y, ceiling, "linear"), torch.tensor([[0.0, 0.1, 0.2, 1.0, 1.0]])
    )


def test_masked_listnet_matches_exact_cross_entropy():
    scores = torch.tensor([[1.0, -8.0, 2.0], [4.0, 3.0, 2.0]], requires_grad=True)
    target = torch.tensor([[0.0, 100.0, math.log(3)], [2.0, 3.0, 4.0]])
    mask = torch.tensor([[True, False, True], [True, False, False]])
    loss = listnet(scores, target, mask)
    assert loss.item() == pytest.approx((math.log(1 + math.e) - 0.75) / 2)
    loss.backward()
    assert scores.grad[0, 1] == 0 and (scores.grad[1] == 0).all()
    with pytest.raises(ValueError):
        listnet(scores, target, torch.zeros_like(mask))


def test_signed_focal_zero_logits_and_extremes():
    z = torch.tensor([[0.0, 0.0, -1000.0, 1000.0, 99.0]], requires_grad=True)
    labels = torch.tensor([[True, False, True, False, False]])
    mask = torch.tensor([[True, True, True, True, False]])
    alpha = torch.tensor([0.7, 0.4, 0.2, 0.8, 0.5])
    value = focal(z, labels, alpha, mask)
    assert value.item() == pytest.approx(0.25 * math.log(2) * (0.7 + 0.6) + 400)
    value.backward()
    assert z.grad.isfinite().all() and z.grad[0, -1] == 0
    assert z.grad[0, 2] < 0 and z.grad[0, 3] > 0


def test_values_enter_exactly_once(rows, schema):
    batch = pack(rows, schema, "fit", "v")
    stats = fit_stats(batch)
    z = torch.linspace(-3, 3, 128).reshape(32, 4)
    u = z.flip(0)
    m = Output(z, None, None)
    v = Output(z, None, u)
    target = gains(batch.labels, stats["ceiling"])

    def ce(s, t):
        return -(t.softmax(1) * F.log_softmax(s, dim=1)).sum(1).mean()

    lm = objective(m, batch, stats)
    lv = objective(v, batch, stats)
    torch.testing.assert_close(lm["listnet"], ce(z.sigmoid(), target))
    torch.testing.assert_close(lv["listnet"], ce(u, target * batch.values))
    torch.testing.assert_close(lv["total"], lv["listnet"] + 0.5 * lm["focal"])
    torch.testing.assert_close(m.scores(batch.values), z.sigmoid() * batch.values)
    torch.testing.assert_close(v.scores(batch.values), u)
    batch.values *= 7
    assert objective(m, batch, stats)["total"] == lm["total"]
    assert objective(v, batch, stats)["listnet"] != lv["listnet"]
    assert torch.equal(v.scores(batch.values, 3), u)
