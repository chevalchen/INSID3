# EXP-005 · 深层支持引导切树

[研究提案](研究提案.md) · [实验结果](实验结果.md) · [主表](results/summary.csv) · [配对检验](results/contrasts.csv) · [核验记录](results/audit.json)

## 只复算统计

在本目录运行以下命令。分析只需 NumPy，制图另需 Pillow。独立历史核验默认从同一仓库的 EXP-003 读取已发布的逐对表，单独下载本目录时可将其路径传给 verify.py。

```bash
python analyze.py
python verify.py ../EXP-003/counts2500.zip
python check_cuts.py
python figures.py
```

- [counts2500.zip](counts2500.zip) 是可直接用 `np.load(..., allow_pickle=False)` 打开的压缩 NumPy 数组集合。按原 manifest 索引排列，保留 query、support、part、index。groups 定义方法顺序。X 的四维依次为样本、配置、A/B/C、TP/FP/FN。K、added、seed 对应总簇数、相对各自 0.60 根的新增簇数、聚合种子。seed 为 −1 表示候选为空。
- depth 维度为 2500 × 10 × 30，第二维见 adaptive，末尾以 NaN 补齐。direct 标识额外调用原版聚合函数交叉检查全部配置的行。
- [分层表](results/by_size_and_part.csv) 的两类分组分别为部件和目标面积，面积按查询物体框内 1024² 真值像素比例计算，5% 归中档，20% 归大档。各组仅宏平均该组实际出现的类别，因此面积分层同时反映类别构成。另见 [31 类明细](results/classes.csv)。
- [停拆表](results/depth_stats.csv) 的 added、zero_pct 和 any_deep_pct 以样本为单位，分位数与 above70_pct 以实际拆分节点为单位。零拆分样本参与均值与比例，不进入深度分位数。
- [配对差值](results/contrasts.csv) 均为 method 减 reference。组内按查询图 ID 绑定所有行，1000 次有放回抽取 1192 个 ID，同一组重采样权重用于全部方法。每次重算按类累计交并和逐对均值。固定配置的百分位区间不校正选优与多重比较。[重新选优](results/reselection.csv) 只作敏感性分析，每次在各自组内重新取最高 C 计算差值。
- [样例索引](results/examples.csv) 保留比较对象、逐对 IoU、变化方向、该方向样本量和索引。若重绘掩码图，向 figures.py 传入服务器生成的 examples.npz 路径。无参数仅重绘核心图。可用 CHART_FONT 指定字体。

## 在已有 WORKII 环境复跑

使用与 EXP-001～004 相同的服务器工作根 EXP_ROOT，并指定已有解释器 PY 和数据根 PART_DATA。目录结构如下，权重、原始数据、特征与快照都留在服务器。代码依赖仓库的 EXP-002/run.py，其中包含 replay、aggregate 和 oracle。不要将项目根目录的同名文件复制过去。

```text
$EXP_ROOT/
  area_e08b4be_01/       # INSID3 源码与 diagnostics/results/{manifest.jsonl,arrays.sha256}
  attribution_3bba82b_01/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
  dinov3/  hub/  insid3_deps/
  insid3_run01/full/     # 固定清单、逐对诊断缓存
  exp003_tree_01/*/snap/ # 2500 个历史快照
  exp005_deep_01/        # 本次运行
```

在仓库根执行，使用新的输出目录。工作环境为两张 RTX 3090、PyTorch 2.14.1+cu126、NumPy 2.2.6、SciPy 1.15.3、scikit-learn 1.7.2。运行前确认已设置环境变量，预留约 90 GiB。建议使用相同版本以核对浮点并列和簇编号。

```bash
set -eu
: "${EXP_ROOT:?}" "${PY:?}" "${PART_DATA:?}"
export PY PART_DATA
dest="$EXP_ROOT/exp005_replay"
mkdir "$dest"
cp experiments/EXP-005/*.py experiments/EXP-005/*.sh experiments/EXP-002/run.py "$dest/"
bash "$dest/run.sh"
cd "$dest"
source environment.sh
"$PY" check_cuts.py --backend
"$PY" figures.py examples.npz
```

1. prepare.py 按原顺序推进采样器，只对本段且尚未生成的行执行特征前向。核对权重、清单、历史数组 SHA-256、查询与支持图、支持掩码、对象框、候选、Top-5 响应与基线。原始与去偏特征各建一棵树。第一段用 sklearn，其余段直接将同一距离矩阵的严格上三角传给 SciPy 平均连接。check_cuts.py 的可选检查另取每段首行的缓存，用另一条路径核对合并子节点、距离和根标签，无需重新提取特征。
2. cuts.py 只使用树、支持响应和候选。平分时优先展开较晚合并的节点。DP 在完整可展开森林上按拆分次数精确优化，未裁剪候选子树。自适应候选限定组仅保留命中候选且响应非常量的节点。相对阈值分母取初始根簇的组内平方和，最低 1e−6。
3. evaluate.py 按相同 patch 成员复用原型。未命中候选的簇权重为零，无法成为种子。其余簇仍用去偏原型选种子、原始特征算种子相似度、去偏特征算平均前景相似度，再乘候选覆盖率，种子权重为 1，合并门槛严格大于 0.2。候选为空返回空掩码。每 250 行额外对照一次未经加速的原聚合。每行检查三组历史标签和逐像素预测。
4. collect.py 从 rows 中的 patch 二值图还原每个预测，再次核算三项像素计数和三组历史预测。analyze.py 生成报表，snapshot.py 将入选配置的 64² 标签和 1024² 压位预测保存为 `snap/NNNN.npz`，键为 `z_方法名` 与方法名。组别见 `snap/index.json`。可按相同索引从 EXP-003 快照读取对应查询图、支持图、真值与响应。所有配置的标签亦保留于 `rows/NNNN.npz` 的 z，方法顺序同 groups。
5. 实跑中准备、评测与复核流水并行。复跑脚本明确限定四段 [0,700)、[700,1300)、[1300,1900)、[1900,2500)，按阶段等待。早期并行评测在 CPU 上对压位掩码计数，后续改用 GPU 整数求和，统一由 collect.py 从网格重新核对。请保留 Python 断言。
