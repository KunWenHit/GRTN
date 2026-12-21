# GRTN

**Geometric Relational Transport Network · 几何关系运输网络**

GRTN 用于半监督图欺诈检测。它沿一跳边与有序二跳路径传递节点表示，再结合节点属性、邻域分布和无标签结构角色，输出每个目标节点的异常分数。

**唯一主模型采用正交运输、稳健统计残差与全局凸融合。** 三个数据集的两档预算已完成三种子开发验证。T-Social、剩余机制消融和正式十种子评估仍待完成。

[模型原理](docs/model.md) · [数据准备](docs/data.md) · [实验协议](docs/protocol.md) · [HIGH 原表](docs/high.md) · [LOW 原表](docs/low.md) · [验证结果](results/summary.md) · [消融方案](docs/ablations.md)

## 模型结构

```mermaid
flowchart LR
    A["原始属性 X 与原生关系图"] --> G["结构角色与端点条件正交运输"]
    G --> H["一跳与有序二跳消息读出"]
    H --> R["图分数 r"]
    A --> B["属性直连与紧凑邻域统计"]
    A --> C["训练经验中秩与关系统计残差"]
    B --> S["属性分数 s"]
    C --> S
    R --> M["全局凸融合"]
    S --> M
    M --> Z["异常概率与单一阈值"]
```

- **正交运输**用端点条件和共享的反对称生成元构造保范映射，沿路径顺序复合。
- **稳健统计残差**保留原始属性直连，补充训练分布位置、关系内相对次序和角色差异。
- **全局凸融合**使用一个初始值为 0.5 的可学习权重，在两个分支的分数之间分配权重。

## 已完成的开发验证

每格为 AUROC / Macro-F1，单位为 %。三个初始化共享固定划分。每项完成 500 轮，取完整验证集 Macro-F1 最佳轮对应的两个指标。

| 数据集 | HIGH | LOW |
|---|---:|---:|
| YelpChi | 93.48 / 83.50 | 82.89 / 70.29 |
| Amazon | 97.59 / 91.58 | 95.56 / 90.98 |
| T-Finance | 97.42 / 93.33 | 96.14 / 89.20 |
| T-Social | 待验证 | 待验证 |

三图六档等权均值为 **93.846 / 86.477**。主模型选型接受 Amazon 和 T-Finance LOW 等范围的现有差距。相对参考表逐列最高值的差、样本标准差和逐种子结果见[汇总](results/summary.md)与[原始记录](results/validation.csv)。文献参考值和本项目的验证均值用途不同，正式测试排名待评估。

## 快速开始

在仓库根目录执行。使用 Python 3.10 或更高版本。仅核对随仓库提供的结果时只需 Python 标准库。

```bash
python summarize.py --check
python -m pip install -r requirements.txt
python -m grtn.check
```

合成图自检覆盖单关系、多关系、主模型与五个消融、阈值平局处理、断点恢复和最佳权重回放。自检使用合成数据，输出与上表分开。

真实训练需要按[数据说明](docs/data.md)准备匹配的图数组和隔离的 TRAIN / VALIDATION 数据包。仓库提供输入哈希、图处理工具和运行代码。数据集、逐节点标签及训练权重由使用者在本地保管。

```bash
python -m grtn.train --dataset Amazon --budget LOW --seed 952252
python ablate.py --batch core
```

第一条命令训练一个主模型。第二条默认只列出待补消融，显式传入 `--run` 才执行。完整命令与断点操作见[实验协议](docs/protocol.md)。

## 仓库导航

| 模块 | 入口 |
|---|---|
| 唯一主模型、属性分支与融合 | [model.py](grtn/model.py) |
| 正交运输与算子对照 | [transport.py](grtn/transport.py) |
| 多跳读出与关系权重 | [graph.py](grtn/graph.py) |
| 图打包、上下文分组和结构角色 | [pack.py](grtn/pack.py) · [prepare.py](grtn/prepare.py) · [role.cpp](grtn/role.cpp) |
| 输入校验、特征与几何采样 | [data.py](grtn/data.py) · [inputs.json](grtn/inputs.json) · [features.py](grtn/features.py) · [sampling.py](grtn/sampling.py) |
| 训练、选轮与检查 | [train.py](grtn/train.py) · [selection.py](grtn/selection.py) · [check.py](grtn/check.py) |
| 消融执行和结果复核 | [ablate.py](ablate.py) · [剩余清单](results/remaining.csv) · [summarize.py](summarize.py) |

## 参考

划分与评价参考 [EOGFD 论文](https://doi.org/10.1109/TEVC.2026.3670317)及[作者实现](https://github.com/BERA-wx/EOGFD)。图数据与基线背景参见 [BWGNN](https://proceedings.mlr.press/v162/tang22b.html)。两张原表各收录 26 种方法，额外收录方法的出处说明随表列出。
