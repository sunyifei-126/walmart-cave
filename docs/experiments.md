# Reproducible experiments

[Quick run](../README.md) · [Inputs](data.md) · [Model](method.md)

## Matched comparison on synthetic slates

```bash
cave-rank generate --out artifacts
python examples/compare.py --schema examples/schema.json --data artifacts --out artifacts/trials.jsonl
```

The [comparison script](../examples/compare.py) keeps the generated data fixed and repeats training with seeds 18, 19 and 20. It prints means and sample standard deviations and writes 21 individual reports, including exposure shares and calibration bins. The probability-only and temperature rows reuse the CaVE-M weights within each seed. Each other arm trains a fresh model. To change the protocol, pass `--seeds 1 2 3 4 5 --epochs 20` to the script.

The table records a CPU run on Python 3.12.13 and PyTorch 2.15.0 with one PyTorch thread. The generator uses seed 18. All 512 test slates contribute to exposure, value ratio and gate statistics. Of these, 463 have nonzero ideal gain for both NDCG variants.

| Model | ndcg@2 | vndcg@2 | ev_ratio | coverage | gate_js |
| --- | ---: | ---: | ---: | ---: | ---: |
| CaVE-M | 0.5468 ± 0.0039 | 0.5923 ± 0.0044 | 0.9182 ± 0.0055 | 0.3165 ± 0.0170 | 0.1144 ± 0.0591 |
| M / probability | 0.8154 ± 0.0042 | 0.7713 ± 0.0026 | 0.5738 ± 0.0058 | 0.7352 ± 0.0106 | 0.1144 ± 0.0591 |
| M / temperature | 0.6702 ± 0.0085 | 0.6933 ± 0.0070 | 0.8169 ± 0.0076 | 0.5540 ± 0.0129 | 0.1144 ± 0.0591 |
| CaVE-V | 0.6910 ± 0.0250 | 0.6971 ± 0.0209 | 0.7220 ± 0.0055 | 0.5629 ± 0.0209 | 0.1352 ± 0.0518 |
| M / shared gate | 0.5473 ± 0.0031 | 0.5927 ± 0.0037 | 0.9224 ± 0.0058 | 0.3036 ± 0.0187 | 0.0000 ± 0.0000 |
| M / per-type gate | 0.5482 ± 0.0041 | 0.5930 ± 0.0057 | 0.9241 ± 0.0059 | 0.2980 ± 0.0189 | 0.0586 ± 0.0195 |
| M / linear labels | 0.5436 ± 0.0086 | 0.5896 ± 0.0086 | 0.9252 ± 0.0061 | 0.2938 ± 0.0195 | 0.1089 ± 0.0565 |

**What happened in these runs?** Probability-only ranking gave the highest vNDCG@2 on this fixture. CaVE-M concentrated top-1 exposure on delivery and achieved a higher EV ratio. The two metrics use different references. One rewards retrieved positive events and the other uses type-level held-out rates. The shared gate had zero divergence but nonzero exposure diversity. Per-type heads and values can differentiate candidates even with identical routing.

The [generator](../src/cave_rank/synthetic.py) draws four input features, type-specific conversion propensities, positive counts or amounts, and predetermined values. It supplies full outcomes for every type. These data are designed to exercise the implementation. Results describe sensitivity to training seeds on a single synthetic split. They do not estimate online lift or establish a best production model.

## Frozen value swap

```bash
cave-rank evaluate --checkpoint artifacts/m.pt --data artifacts/test.jsonl --probability-only
cave-rank evaluate --checkpoint artifacts/m.pt --data artifacts/test.jsonl
cave-rank evaluate --checkpoint artifacts/m.pt --data artifacts/test.jsonl --scale reward=4
```

With seed 18, reward took the first position in 12.70% of requests under the original values and 88.67% with the multiplier. The gate JS remained 0.0661. The multiplier affects selection only. Evaluation keeps the original values fixed for vNDCG and EV ratio, allowing a comparison against the same reference. To change that reference as well, supply a new evaluation file with updated values. CaVE-V rejects scoring overrides.

## Reliability

```bash
cave-rank calibrate --checkpoint artifacts/m.pt --data artifacts/valid.jsonl --out artifacts/cal.pt
cave-rank evaluate --checkpoint artifacts/cal.pt --data artifacts/test.jsonl --bins
```

Fit the temperatures on validation data only. For seed 18, reward ECE on the test split changed from 0.1711 to 0.1033 and orders ECE from 0.1311 to 0.0274. The per-type NLL criterion and binned ECE measure different things. Check each new split separately.

## Label richness at equal prevalence

```bash
cave-rank dispersion
```

This separate experiment implements the mechanism in Section 4 with a shared event mask for all four columns. The positive rate was 0.4109 over 4,096 observations. The ordinal labels use three and five levels including zero. Positive continuous amounts follow a lognormal distribution. The exact sampling distributions are project choices.

| Type | Raw gap CV | After multiplying by 1,000 | After normalized log1p |
| --- | ---: | ---: | ---: |
| Binary | 0.0000 | 0.0000 | 0.0000 |
| Ordinal, 3 levels | 0.3480 | 0.3480 | 0.3108 |
| Ordinal, 5 levels | 0.4728 | 0.4728 | 0.4059 |
| Continuous | 1.8195 | 1.8195 | 0.6181 |

Equation 3 uses the nonzero absolute gaps over unordered pairs. [difference_cv](../src/cave_rank/metrics.py) sorts the labels and accumulates the first two moments of gaps against prior groups. Equal labels enter together so ties contribute no pairs. This computes population standard deviation divided by mean in O(n log n) time. Scalar rescaling leaves the ratio unchanged. The diagnostic measures label gaps only. A sensitivity in gradient norms or ranking quality would require a separate experiment.

## Metric conventions

- **NDCG@2** uses binary events. **vNDCG@2** uses event times original value as the direct gain. Both discount rank `r` by `1/log2(r + 1)`. Each metric skips rows with zero ideal DCG and reports the number retained.
- **EV ratio** estimates an event rate for each type using eligible held-out observations. Multiply each rate by the request-specific value. Divide the sum for top-1 choices by the sum for per-request oracle maxima. These rates enter evaluation only.
- **Coverage** is one minus the sum of squared top-1 shares. With four equally exposed types its maximum is 0.75. **Gate JS** averages Jensen–Shannon divergence in nats over co-eligible unordered pairs.
- **AUC** gives ties half credit. **ECE** uses ten equal-width probability bins with the right endpoint 1 included in the last bin. Undefined quantities are emitted as JSON null. Score ties preserve schema order.

## Local verification

```bash
python -m pip install 'torch==2.15.0' -e '.[dev]'
ruff check src tests examples
ruff format --check src tests examples
python -m pytest -q
python -m build
```

The [tests](../tests) exercise manual expert mixing, signed focal terms, masked ListNet, gradients, missing observations, value placement, ties, calibration, gate divergence, CSV conversion, checkpoint round trips, candidate order and CLI execution. Use a compatible CPU build of PyTorch for your platform. Small numerical differences between kernels can change nearly tied scores.
