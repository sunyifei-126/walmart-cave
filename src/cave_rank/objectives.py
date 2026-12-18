"""Common-event classification and within-request top-one ListNet."""

import torch
from torch.nn import functional as F


def gains(y, ceiling, transform="log"):
    y = y.minimum(ceiling)
    if transform == "log":
        return y.log1p() / ceiling.log1p()
    if transform == "linear":
        return y / ceiling
    raise ValueError("unknown normalization")


def listnet(scores, target, mask):
    if not mask.any(dim=1).all():
        raise ValueError("empty supervised slate")
    weights = target.masked_fill(~mask, -torch.inf).softmax(-1)
    logp = scores.masked_fill(~mask, -torch.inf).log_softmax(-1)
    # Zero the masked log probabilities before multiplication to avoid 0 * -inf.
    return -(weights * logp.masked_fill(~mask, 0)).sum(-1).mean()


def focal(logits, events, alpha, mask, gamma=2.0):
    signed = torch.where(events, logits, -logits)
    balance = torch.where(events, alpha, 1 - alpha)
    terms = balance * torch.sigmoid(-signed).pow(gamma) * F.softplus(-signed)
    return terms.masked_fill(~mask, 0).sum(-1).mean()


def objective(out, batch, stats, transform="log", weight=0.5, gamma=2.0):
    """Eq. 5 ranks probabilities. Eq. 6 ranks utilities and weights target gains."""
    target = gains(batch.labels, stats["ceiling"], transform)
    if out.utility is None:
        scores = out.probabilities()
    else:
        scores = out.utility
        target = target * batch.values
    rank = listnet(scores, target, batch.observed)
    event_loss = focal(out.logits, batch.labels > 0, stats["alpha"], batch.observed, gamma)
    return {"total": rank + weight * event_loss, "listnet": rank, "focal": event_loss}
