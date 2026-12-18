# CaVE · Value-aware conversion ranking in PyTorch

[简体中文](README.zh-CN.md) · [Input format](docs/data.md) · [Equations and code](docs/method.md) · [Experiments](docs/experiments.md)

Which offer should occupy a promotional slot when success means a signup, a delivery count or a cash amount? CaVE predicts the probability of **any positive outcome** for each conversion type. This PyTorch project implements both ranking rules from [CaVE: Comparable-Value Mixture-of-Experts for Ranking Heterogeneous Conversions](https://arxiv.org/abs/2612.25649).

| Mode | ListNet learns from | Serving score | When to use |
| --- | --- | --- | --- |
| CaVE-M | Normalized outcomes | Probability × supplied value | Change the value policy on a frozen model |
| CaVE-V | Value-weighted normalized outcomes | Learned utility | Rank without looking up values during serving |

## What's included

- [Type-conditioned mixture of experts](src/cave_rank/model.py), per-type conversion heads and optional utility heads.
- [Masked ListNet and focal loss](src/cave_rank/objectives.py) for binary, count and continuous labels in one slate.
- [Synthetic data](src/cave_rank/synthetic.py), a [CSV converter](examples/from_csv.py), checkpoint loading and optional temperature scaling.
- [Evaluation](src/cave_rank/metrics.py) with NDCG@2, value-weighted NDCG@2, EV ratio, exposure shares, coverage, gate divergence, AUC and calibration.
- [Matched experiments](examples/compare.py) comparing two modes, frozen probabilities, normalization, calibration and gate variants.

## Rank a slate

Run these commands at the repository root in a fresh Python 3.12 environment. This example pins the tested PyTorch version. The default generator creates 1,024 training, 256 validation and 512 test requests. The [two prediction requests](examples/requests.jsonl) require no labels.

```bash
python -m pip install 'torch==2.15.0' -e '.[dev]'
cave-rank generate --out artifacts
cave-rank train --schema examples/schema.json --mode m --data artifacts/train.jsonl --checkpoint artifacts/m.pt
cave-rank predict --checkpoint artifacts/m.pt --data examples/requests.jsonl --k 2
cave-rank evaluate --checkpoint artifacts/m.pt --data artifacts/test.jsonl
```

The first request ranks delivery first. Change only the value of a reward redemption and keep the same checkpoint.

```bash
cave-rank predict --checkpoint artifacts/m.pt --data examples/requests.jsonl --scale reward=4 --k 2
```

The following results come from the [seed 18 CPU run](docs/experiments.md). Scores are rounded. The delivery and reward probabilities stay fixed while their order reverses.

| Type | Probability | Value | Score | Value after swap | New score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Delivery | 0.6422 | 3.5 | **2.2475** | 3.5 | 2.2475 |
| Reward | 0.3224 | 2.0 | 0.6448 | 8.0 | **2.5793** |

Each output line contains a `ranking` array. A result has `type`, `p` and `score`. Use `--explain` to see each gate's distribution over experts.

```python
from cave_rank.data import read
from cave_rank.ranker import Ranker

model = Ranker.load("artifacts/m.pt")
requests = read("examples/requests.jsonl")
print(model.predict(requests, k=2, explain=True))
```

## Compare training and serving choices

```bash
cave-rank train --schema examples/schema.json --mode v --data artifacts/train.jsonl --checkpoint artifacts/v.pt
cave-rank evaluate --checkpoint artifacts/v.pt --data artifacts/test.jsonl
python examples/compare.py --schema examples/schema.json --data artifacts --out artifacts/trials.jsonl
```

Inspect the [experiment table](docs/experiments.md) alongside the [method guide](docs/method.md). A type-blind gate forces identical expert mixtures, but separate heads can still produce distinct rankings. The project measures both routing and exposure.

Run `python -m pytest -q` for numerical and end-to-end tests. The examples use synthetic outcomes and assigned value inputs. The project covers the ranking stage. It does not estimate causal effects or reproduce production traffic and online experiments.

[Paper citation](CITATION.cff) · [MIT license](LICENSE)
