# CaVE · 用 PyTorch 对不同类型的转化统一排序

[English](README.md) · [输入格式](docs/data.md) · [公式与代码](docs/method.md) · [实验结果](docs/experiments.md)

一个推广位要在注册、配送和返现之间做选择。注册只看是否成功，配送按次数计，返现按金额计，原始数字很难直接比较。CaVE 先预测每种转化**是否会发生**，再把价值引入排序。这个 PyTorch 项目实现了论文 [CaVE: Comparable-Value Mixture-of-Experts for Ranking Heterogeneous Conversions](https://arxiv.org/abs/2612.25649) 中的两种排序方式。

| 模式 | ListNet 的训练信号 | 推理分数 | 适用场景 |
| --- | --- | --- | --- |
| CaVE-M | 归一化后的转化标签 | 转化概率 × 外部价值 | 调整价值策略时复用同一模型 |
| CaVE-V | 价值加权后的归一化标签 | 模型输出的效用分 | 推理时无需查询价值 |

## 项目内有什么

- [按转化类型路由的混合专家网络](src/cave_rank/model.py)，每种类型有独立的转化预测头，CaVE-V 额外提供效用头。
- [带掩码的 ListNet 与 Focal Loss](src/cave_rank/objectives.py)，在同一候选列表中处理二元、计数和连续标签。
- [人工数据生成器](src/cave_rank/synthetic.py)、[CSV 转换工具](examples/from_csv.py)、检查点读写和按类型进行的温度校准。
- [离线评估](src/cave_rank/metrics.py)，包含 NDCG@2、价值加权 NDCG@2、EV 比率、首位曝光占比、覆盖度、门控分布差异、AUC 和校准误差。
- [对照实验脚本](examples/compare.py)，比较两种打分方式、纯概率排序、标签归一化、校准和门控结构。

## 对一组候选排序

在项目根目录使用全新的 Python 3.12 环境，以下命令指定了本次验证过的 PyTorch 版本。默认生成 1,024 条训练请求、256 条验证请求和 512 条测试请求。[两条预测示例](examples/requests.jsonl)不需要标签。

```bash
python -m pip install 'torch==2.15.0' -e '.[dev]'
cave-rank generate --out artifacts
cave-rank train --schema examples/schema.json --mode m --data artifacts/train.jsonl --checkpoint artifacts/m.pt
cave-rank predict --checkpoint artifacts/m.pt --data examples/requests.jsonl --k 2
cave-rank evaluate --checkpoint artifacts/m.pt --data artifacts/test.jsonl
```

第一条请求中，配送排在首位。将返现的价值乘以 4，保持同一个模型检查点，再看排序变化。

```bash
cave-rank predict --checkpoint artifacts/m.pt --data examples/requests.jsonl --scale reward=4 --k 2
```

下表来自[随机种子为 18 的 CPU 实验](docs/experiments.md)，分数经过四舍五入。两种转化的预测概率保持不变，返现的排序分超过配送。

| 类型 | 概率 | 初始价值 | 初始分数 | 调整后价值 | 调整后分数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 配送 | 0.6422 | 3.5 | **2.2475** | 3.5 | 2.2475 |
| 返现 | 0.3224 | 2.0 | 0.6448 | 8.0 | **2.5793** |

命令行每行输出一个包含 `ranking` 数组的 JSON 对象。每个候选返回类型 `type`、概率 `p` 和排序分 `score`。加上 `--explain` 可以查看每种类型在各个专家上的路由权重。

```python
from cave_rank.data import read
from cave_rank.ranker import Ranker

model = Ranker.load("artifacts/m.pt")
requests = read("examples/requests.jsonl")
print(model.predict(requests, k=2, explain=True))
```

## 比较两种价值使用方式

```bash
cave-rank train --schema examples/schema.json --mode v --data artifacts/train.jsonl --checkpoint artifacts/v.pt
cave-rank evaluate --checkpoint artifacts/v.pt --data artifacts/test.jsonl
python examples/compare.py --schema examples/schema.json --data artifacts --out artifacts/trials.jsonl
```

结合[实验结果](docs/experiments.md)和[方法说明](docs/method.md)可以看到，共享门控让不同类型使用完全相同的专家权重，但各自的预测头仍可能给出不同分数。项目分别测量门控分布差异和实际曝光分布。

运行 `python -m pytest -q` 检查关键公式和端到端流程。示例使用人工生成的标签和外部指定的价值。项目实现排序环节，未估计因果增量价值，也未复现论文中的生产流量和线上实验。

[论文引用](CITATION.cff) · [MIT 许可](LICENSE)
