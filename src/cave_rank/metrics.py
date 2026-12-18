"""Offline ranking, exposure, routing and calibration diagnostics."""

import itertools
import math

import torch


def order(scores, eligible):
    # Ties break in schema order. Ineligible items always come last.
    return scores.masked_fill(~eligible, -torch.inf).argsort(
        dim=1, descending=True, stable=True
    )


def ndcg(gain, ranking, k=2):
    gain = gain.double()
    discount = (
        torch.arange(2, min(k, gain.size(1)) + 2, dtype=torch.float64).log2().reciprocal()
    )
    dcg = (gain.gather(1, ranking[:, :k]) * discount).sum(1)
    ideal = (gain.sort(1, descending=True).values[:, :k] * discount).sum(1)
    keep = ideal > 0
    if not keep.any():
        return None, 0
    return (dcg[keep] / ideal[keep]).mean().item(), int(keep.sum())


def gate_js(gates, eligible):
    """Average over co-eligible unordered pairs, in nats."""
    total = 0.0
    count = 0
    for i, j in itertools.combinations(range(gates.size(1)), 2):
        both = eligible[:, i] & eligible[:, j]
        a, b = gates[both, i].double(), gates[both, j].double()
        m = (a + b) / 2
        # xlogy(0, 0) = 0, including coordinates absent in both distributions.
        js = (torch.xlogy(a, a) - torch.xlogy(a, m) + torch.xlogy(b, b) - torch.xlogy(b, m)) / 2
        total += js.sum().item()
        count += len(a)
    return max(0.0, total / count) if count else None


def auc(scores, positive):
    """Mann–Whitney probability, awarding half credit for ties."""
    npos = int(positive.sum())
    nneg = len(scores) - npos
    if not npos or not nneg:
        return None
    _, idx = torch.unique(scores, sorted=True, return_inverse=True)
    neg = idx[~positive].bincount(minlength=int(idx.max()) + 1).double()
    credit = neg.cumsum(0) - 0.5 * neg
    return (credit[idx[positive]].sum() / (npos * nneg)).item()


def calibration(p, events):
    if not len(p):
        return {"n": 0, "rate": None, "ece": None, "auc": None, "bins": []}
    p = p.double()
    bins = (p * 10).long().clamp(max=9)
    details = []
    ece = 0.0
    for b in bins.unique().tolist():
        keep = bins == b
        observed = events[keep].double().mean().item()
        predicted = p[keep].mean().item()
        n = int(keep.sum())
        ece += n * abs(predicted - observed) / len(p)
        details.append({"bin": b, "n": n, "mean_p": predicted, "rate": observed})
    return {
        "n": len(p),
        "rate": events.double().mean().item(),
        "ece": ece,
        "auc": auc(p, events),
        "bins": details,
    }


def summarize(scores, probabilities, gates, batch, names):
    if not torch.equal(batch.observed, batch.eligible):
        raise ValueError("metrics require complete outcomes on eligible candidates")
    eligible = batch.eligible
    events = (batch.labels > 0) & eligible
    ranking = order(scores, eligible)
    winners = ranking[:, 0]
    share = winners.bincount(minlength=len(names)).double() / len(winners)
    binary, n = ndcg(events, ranking)
    weighted, nv = ndcg(events.double() * batch.values, ranking)
    # Appendix B uses held-out event rates, never the model's probability.
    rate = events.sum(0).double() / eligible.sum(0).clamp_min(1)
    reference = (rate * batch.values).masked_fill(~eligible, 0)
    achieved = reference.gather(1, winners[:, None]).sum()
    oracle = reference.amax(dim=1).sum()
    diagnostic = {}
    for i, name in enumerate(names):
        valid = eligible[:, i]
        diagnostic[name] = calibration(probabilities[valid, i], events[valid, i])
    return {
        "requests": len(winners),
        "ndcg@2": binary,
        "ndcg_rows": n,
        "vndcg@2": weighted,
        "vndcg_rows": nv,
        "ev_ratio": (achieved / oracle).item() if oracle > 0 else None,
        "coverage": 1 - share.square().sum().item(),
        "top1_share": dict(zip(names, share.tolist(), strict=True)),
        "gate_js": gate_js(gates, eligible),
        "calibration": diagnostic,
    }


def difference_cv(values):
    """Eq. 3. Sum both moments of nonzero pair gaps without building an n² array."""
    first = second = 0.0
    prior = prior_sum = prior_squares = 0
    pairs = 0
    for value, group in itertools.groupby(sorted(values)):
        n = sum(1 for _ in group)
        pairs += prior * n
        first += n * (prior * value - prior_sum)
        second += n * (prior * value**2 - 2 * value * prior_sum + prior_squares)
        prior += n
        prior_sum += n * value
        prior_squares += n * value**2
    if not pairs:
        return None
    return math.sqrt(max(0.0, pairs * second / first**2 - 1))
