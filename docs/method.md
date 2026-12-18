# From one slot to two ranking rules

The equations refer to [CaVE v1](https://arxiv.org/html/2612.25649v1). One row describes a decision over conversion types. The first axis is always the batch of requests. Only candidates within the same request compete for rank.

## Common event and strength

Equations 1–2 turn each raw outcome into a common event `C = 1[y > 0]`. A signup, three deliveries and a reward of 5.50 each correspond to one positive event. The [objective](../src/cave_rank/objectives.py) also keeps the strength of the outcome using the concave gain from Section 3.2.

```text
gain_t = log1p(min(y_t, M_t)) / log1p(M_t)
```

The project takes the maximum observed training label as `M_t` and substitutes one for an all-zero column. `--transform linear` uses the same cap and divides directly by it. Missing outcomes are excluded by a separate mask.

## Routing and heads

[CaVE.forward](../src/cave_rank/model.py) implements Section 3.3. Let `B` be requests, `T` types, `F` input features, `D` type embedding width, `K` experts and `H` hidden width.

| Quantity | Shape | Computation |
| --- | --- | --- |
| Context | `[B,F]` | Training-standardized features |
| Expert pool | `[B,K,H]` | Evaluate each shared MLP once per request |
| Gate inputs | `[B,T,F+D]` | Concatenate each context and each type embedding |
| Routing | `[B,T,K]` | Shared affine map and softmax over experts |
| Representation | `[B,T,H]` | Batched product of routing and expert pool |
| Conversion logit | `[B,T]` | Separate linear head per type |
| Utility in V | `[B,T]` | Separate scalar-output MLP per type |

The additive embedding term shifts the expert logits by type. `--gate shared` removes it and broadcasts a single gate across types. This guarantees zero inter-type gate divergence. Different output heads can still yield different scores. `--gate per-type` gives each type its own affine projection on the user features.

## Training versus serving

Equations 4–6 and Appendix B distinguish the following paths. Let `p = sigmoid(logit)` and let `V` denote the supplied value of a conversion. Both variants use top-one ListNet. The softmax target and the predicted distribution are normalized over the **observed types in a single row**.

| | CaVE-M | CaVE-V |
| --- | --- | --- |
| Target distribution | `softmax(gain)` | `softmax(V × gain)` |
| Predicted distribution | `softmax(p)` | `softmax(utility)` |
| Serving order | Descending `p × V` | Descending `utility` |

For example, two observed types with gains 0 and 1 produce ListNet weights of about 0.269 and 0.731. A CaVE-V value of 2 on the second type changes its target weight to about 0.881. Value therefore changes training gradients in V. Applying it again at inference would double-count it. Utility scores can be negative and have no probability interpretation. In M, changing values after training leaves the gate and probabilities intact.

For each observed candidate, let `s` be the conversion logit for positives and its negative for negatives. The focal term is `a × sigmoid(−s)^gamma × softplus(−s)`. The class factor `a` is `alpha_t` for positives and `1 − alpha_t` for negatives. The project uses normalized inverse class frequencies with Laplace smoothing, `alpha_t = 1 − (positives + 1)/(observations + 2)`. This keeps both classes weighted even in small samples.

The final objective averages the per-request ListNet cross-entropy plus `lambda` times the **sum** of its observed focal terms. For a fully observed row of all zeros, the target distribution is uniform. Singleton rows have zero ranking gradient. The conversion loss still supplies gradients in both cases.

## Defaults and scope

| Source | Settings |
| --- | --- |
| Section 3 and Appendix B | 4 experts, hidden width 128, type embedding width 32, focal multiplier 0.5, Adam at 0.001 |
| Project choices | Two hidden ReLU layers per expert, one hidden ReLU layer per utility head, affine biases, gamma 2, batch size 64, 10 epochs, seed 18, gradient norm cap 5 |
| Optional calibration | Per-type temperature on conversion logits chosen by validation binary log loss over 81 logarithmically spaced values from 0.1 to 10. Keep 1 for missing or single-class data. |

Focal training does not guarantee calibration. Check held-out reliability by type. Temperature scaling can change the joint CaVE-M ranking even though it preserves within-type ordering. In V it affects only reported probabilities. The external values represent user-provided assumptions. Any causal interpretation depends on how they were estimated and on the exposure policy.
