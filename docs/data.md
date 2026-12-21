# 数据与特征生成

[输入登记表](../grtn/inputs.json)保存四图的节点数、关系计数、输入文件 SHA-256、各档 TRAIN / VALIDATION 规模及 ID 顺序摘要。开展真实训练需要与登记表相符的文件。仓库提供模型和工具，原始数据、图数组、标签、完整节点列表和权重均由实验方在仓库外管理。仅有论文或下载链接时，可以运行合成图自检和结果复算。

图数据的公开来源参见 [DGL FraudDataset](https://github.com/dmlc/dgl/blob/master/python/dgl/data/fraud.py)、[BWGNN](https://github.com/squareRoot3/Rethinking-Anomaly-Detection) 和 [EOGFD](https://github.com/BERA-wx/EOGFD)。下载版本、顺序、序列化和预处理差异都会影响哈希。原始图与划分包需要按各自的数据使用条件取得。

## 目录结构

以 Amazon 为例，其他数据集使用 YelpChi、T-Finance 和 T-Social 作为目录名。

```text
data/Amazon/
├── x.npy
├── edges.npy
├── types.npy
├── ptr.npy
├── degree.npy
├── groups.npy
├── roles.npy
├── HIGH/train_val.npz
└── LOW/train_val.npz
```

- `x.npy` 为 C 顺序 float32 原始属性，形状为节点数 × 特征维度。
- `edges.npy` 为 int64 的 2 × E 数组，源在前、目标在后。先按目标排序，同一目标内按源排序，去重、去自环，双向弧的关系位一致。入边 CSR 指针 `ptr.npy` 和入度 `degree.npy` 均为 int64。
- `types.npy` 为 uint8 多标签位集。Amazon 的 net_upu、net_usu、net_uvu 和 YelpChi 的 net_rsr、net_rtr、net_rur 分别按位 1、2、4 排列。单关系边类型为 0。重叠关系的边只存一次，属性聚合按各自有效关系计入。
- `groups.npy` 为与弧对齐的 uint8 上下文分组。三个组编码为 0、1、2。`roles.npy` 为节点数 × 24 的 float32 数组。
- 每个 `train_val.npz` 只包含 `train_ids`、`train_y`、`val_ids` 和 `val_y`，均为一维数组。ID 按原节点顺序升序排列，标签为对应的二元标签。数据管理端按照[协议](protocol.md)预先分层划分并导出。训练端验证预算、文件摘要、ID 哈希、顺序、类别、范围和互斥性。公开入口没有读取全量标签或评估保留集的路径。

## 从已隔离的划分重建数据包

已有登记的 train_val.npz 时直接按上述目录放置。若持有相同划分的四个独立数组，将 train_ids.npy、train_y.npy、val_ids.npy、val_y.npy 放入输入目录下对应的预算子目录，例如 inputs/Amazon/LOW。以下命令在核对成员、正例数和顺序后重建压缩包。最终仍须通过登记的文件摘要。

```bash
python -m grtn.pack --dataset Amazon --source inputs/Amazon --split-only LOW
```

## 从无标签图重建

已有全部登记文件时直接运行训练。需要重建图时，先准备单独的无标签目录。目录包含 `x.npy` 和各原生关系的 2 × E 整数边数组，每个文件以关系名称命名，例如 `net_upu.npy`。单关系文件名为 `edge.npy`。所有弧均按图原生方向提供，包含反向弧。输入打包脚本移除自环、合并重复弧，生成关系位与 CSR。它只接受与项目参考哈希一致的输出。

```bash
python -m grtn.pack --dataset Amazon --source inputs/Amazon --data data
g++ -O3 -shared -fPIC -fopenmp grtn/role.cpp -o role.so
python -m grtn.prepare --dataset Amazon --data data --library role.so
```

上述编译命令面向 Linux 和带 OpenMP 的 GCC。C++ 组件用于重建结构角色。已有登记角色数组时无需编译。重建过程先保存候选数组，通过摘要核对后才登记，数值库或序列化导致的偏差会触发校验错误。对照实测结果时须使用原始登记文件。

## 分组与角色的范围

分组是预先固定的传导式无标签图属性。生成器对全图原始特征做列标准化，经固定种子 0 的高斯投影得到 16 维单位向量。归一化后转为 float32，再计算边差异。每条边使用余弦差、端点对数度差和 8 个 MinHash 签名估计的共同邻居数。三项用全图边的第 5 和第 95 百分位缩放，第三项取反后等权平均，以 0.3333 和 0.6667 分位点分组，边界相等归中组。此处使用全图无标签统计。模型中带预算的经验中秩、属性标准化和角色标准化只使用对应 TRAIN。

结构角色的前 16 维来自去掉中心和直接邻居后的二跳节点、度分布、分组度和路径计数。后 8 维为中心对数度、三个分组比例、三个原生关系占比和分组熵。单关系图原生关系位占比保持零。角色生成器仅接收无标签输入。

## 采样与运行资源

采样随机种子为 13。每个目标每组至多取 12 条一跳弧，有序二跳路径至多 64 条。为保留已登记的随机流，二跳抽样先按每组 6 条的锚点消耗随机数，实际一跳集合由独立的固定前缀排列产生。节点编号参与索引与固定抽样，运输方向由物理端点顺序给出。输入哈希和顺序应一起核验。

T-Social 包含约 1.46 亿条弧。公开训练入口按批生成大图面板并从主存取残差特征，关系归约和完整角色生成仍需大容量主存。真实数据的资源上限、重建一致性和恢复性能待实测。
