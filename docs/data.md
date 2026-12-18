# Data contract

[Quick run](../README.md) · [Model](method.md) · [Experiments](experiments.md)

## Schema and records

[The schema](../examples/schema.json) fixes the feature order, type order and label domains. Replace the names and types to use your own data. The schema requires at least one numeric feature and two conversion types. The generator always uses the four-type example schema.

Each UTF-8 JSON line describes one decision. A candidate key represents one conversion type within that decision. For example, a partially labeled request might contain

```json
{
  "features": {"visits": 11, "basket": 36.5, "recency": 2, "affinity": 0.8},
  "candidates": {
    "delivery": {"label": 2, "value": 3.5},
    "reward": {"label": null, "value": 2.0},
    "signup": {"label": 0, "value": 1.4}
  }
}
```

Here, delivery converted twice, signup was observed without a conversion, reward has an unknown outcome and orders was ineligible. The training mask covers delivery and signup. A prediction on this request can rank all three eligible types. Remove the line breaks within each record before saving as JSONL.

| Field | Contract |
| --- | --- |
| `features` | Exactly the schema keys with finite numeric values. No IDs, outcomes or post-decision fields. |
| `candidates` | Nonempty subset of known type names. Omit a type when it is ineligible. Use an empty object for an eligible type with no supplied fields. |
| `label` | Zero or one for binary, a nonnegative integer for count, a nonnegative real for continuous. Omit or set to null for an unknown outcome. |
| `value` | Nonnegative externally supplied benefit conditional on conversion, in a common unit and time horizon across types. Zero is a valid value. |

The [reader](../src/cave_rank/data.py) rejects duplicate keys, unknown fields, booleans and nonfinite numbers. Numeric magnitudes must be zero or between 1e−30 and 1e12. Use moderate units to keep float32 precision and avoid extreme softmax targets. Rows are aligned to the saved schema regardless of JSON key order.

## Required inputs by stage

| Stage | Labels | Values |
| --- | --- | --- |
| Fit CaVE-M | At least one observed per row | Optional |
| Fit CaVE-V | At least one observed per row | Required for each observed candidate |
| Calibrate | At least one observed per row | Optional |
| Evaluate either mode | All eligible types | All eligible types |
| Predict CaVE-M | Ignored | All eligible types unless ranking by probability alone |
| Predict CaVE-V | Ignored | Optional, unused in scoring |

Every type needs a labeled example somewhere in training. Only observed types participate in both ListNet distributions and focal loss. A row with just one observed type contributes only to focal loss. Logs with one exposed choice per request cannot supply within-slate comparisons by themselves. Missing labels may depend on the logging policy. Masking alone cannot correct selection bias.

For real data, separate entire requests chronologically before fitting. Keep a complete outcome window and resolve equal timestamps consistently at the split boundary. Use only features and value estimates available at the decision time. Keep validation for calibration or model selection and test for final metrics.

## Long-form CSV

The [example CSV](../examples/slates.csv) has one record per eligible type and repeats request-level features. The converter groups records by `request`, preserves first appearance, rejects inconsistent features and repeated types, then drops the request key. Blank label or value cells indicate missing data. Provide the header columns even when all cells in a column are blank.

```bash
python examples/from_csv.py examples/slates.csv artifacts/small.jsonl --schema examples/schema.json --stage evaluate
cave-rank train --schema examples/schema.json --mode m --data artifacts/small.jsonl --epochs 1 --checkpoint artifacts/small.pt
```

For other inputs set `--stage fit|calibrate|evaluate|predict` and `--mode m|v` on the converter. These two hand-written requests illustrate the format. Use the larger generated splits for the [comparison](experiments.md). The paper's impression logs and value pipeline are proprietary.

## Persistence

Training fits feature means, population standard deviations, per-type ceilings and class weights on the training split. Near-constant feature scales fall back to one. [Ranker.save](../src/cave_rank/ranker.py) stores these statistics, the schema, model configuration, parameters and temperatures. Loading reconstructs the model on CPU with `weights_only=True`. Optimizer state is omitted. Keep the same feature semantics, type meanings and units for every stage.

The CLI reads a split into memory. It trains in shuffled minibatches and computes evaluation logits in chunks of 512. Larger datasets require a streaming reader and separate passes for training statistics and global metric aggregation.
