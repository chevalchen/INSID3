# EXP-014　固定双域得分场上的 IoU 切分

[预注册](研究提案.md) · [实验结果](实验结果.md) · [推理与评估](run14.py) · [统计](analyze14.py)

分支 exp-EXP-014-iou-cut，父提交 83c592d，提案 d6a9e42。2 号机归档在 `/data6/chensq/UFSAM2/insid3_round1/exp014_iou_01`。复现请在同级空目录放入本目录的 py、sh 脚本，以 LF 换行保存，保留原目录不动。

## 环境和运行

沿用 [EXP-013](../EXP-013/README.md) 的依赖、位置基底、冻结权重和 seed 0 快照。父目录需保留 exp013_em_01 的 run.sh、Python 源码、fold{0..3}p{1,2}.npz 和该轮要求的 EXP-010/011/012 目录、insid3_deps、insid3_crf、dinov3、attribution_3bba82b_01/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth。快照入口见 [sample](../EXP-010/run_exp010.py)。使用 /data6/chensq/miniconda3/envs/insid3/bin/python。

```bash
CARDS="1 0 1 0 1 0" bash run.sh >pipeline.log 2>&1
# 追加对照测速，确认主测速已完成再执行
bash extra.sh >results/extra_check.log 2>&1
source <(grep '^export PY=' ../exp013_em_01/run.sh)
"$PY" probe.py
```

每 10 对动态领任务，文件临时写入后原子改名。run.sh 在已有阶段锁目录上会退出。GPU 0 需可用于单卡测速与案例复绘。原始运行中先启动全量任务，再部署汇总和分析脚本。首次启动在加载旧版同名 collect 模块时失败，尚未产生样本，已解除该依赖。预注册测速启动后扩展了独立补测入口、单组推理接口和图表，未改全量评分逻辑、模型或候选列表。审计哈希记录分析时文件版本。

## 执行路径

- [run14.py](run14.py) 的 all_scores 一次构造 12 个候选。独立预测可用 masks(predict(p, tag))[0]，p 是 EXP-013 Prior 实例。只接收特征、Support 掩码和图像，评估函数另行读取标签。base 即 fixedCM9，joint 为锁定主方法。once 只取 t=0。常量组直接平移，退化 Support 沿用基线。joint 在原网格空、满或临界带为空时不改变预测。
- [merge.py](merge.py) 校验样本编号、Support 面积、基线计数、Oracle 和阶段间一致性，选出最佳常量，写入 [短名单](short.json)。第二阶段从第一阶段缓存复用连续场，只有同对像素完全相同才复用 CRF。缓存不进入 Git。
- [bench.py](bench.py) 每方法从头提取特征，四组主测速与三组补测分开存放。field 含 Prior 构造及固定场求解，decision 为新决策，decode 为上采样与截断，head 为三项之和。仅 IoU 组同样调用共享的 decide，计时含未用的支持比例计算。每对方法轮换前后检查 GPU 竞争。额外对照由 [extra.sh](extra.sh) 调起，不参与主方法选择。
- [analyze14.py](analyze14.py) 重算配对区间和临界区统计。[plot14.py](plot14.py) 从缓存重绘案例。仅复核时可在含完整归档的副本执行下列命令。verify14 每折核对前 100 对，merge 对全量执行校验。

```bash
source <(grep '^export PY=' ../exp013_em_01/run.sh)
"$PY" verify14.py
"$PY" analyze14.py
CUDA_VISIBLE_DEVICES=0 "$PY" plot14.py
```

## 统计文件

summary、folds、classes 为四折、分折及分类计数，C 为类别 mIoU，pair 为逐对平均。contrasts 的差值方向为 tag 减 reference，单位为百分点。by_area 按 64² Support 面积分档。multi 沿用 EXP-013 区域覆盖定义。oracle 以基线场作共同参照，once 使用相同原始排序。sweep、direction、permutation 仅作 64² 逐对诊断。diagnostics 按 g 等宽分为五档，统计有临界带样本，band_purity 为网格真前景占比，added_purity 为全分辨率 CRF 前新增像素精确率。added 按折统计扩张组相对 base 的变化。

补充脚本 [probe.py](probe.py) 从第一阶段归档生成逐类扫描、偏移分布及软 IoU 可靠性分档。Git 版移除了该脚本末尾一个空行，audit.json 记录服务器原文件哈希。补测日志仅清理行尾空格。
