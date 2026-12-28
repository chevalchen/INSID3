# EXP-009　候选分歧区域验证与局部补全

[实验报告](实验结果.md) · [四折统计](results/summary.csv) · [配对检验](results/contrasts.csv) · [核验](results/audit.json)

## 从本地计数复算

GitHub 仅保留汇总表、核验结果、图表及代码。逐样本计数包保留在实验环境，首次复跑须先按下文生成。

将 EXP-009 与 EXP-008 放在同一父目录，保留各自四份 counts_fold*.zip。在 EXP-009 运行以下命令，需要 NumPy 和 Pillow，绘图使用 Segoe UI 或 DejaVu Sans。

```bash
python analyze.py
python figures.py
```

四份归档为不含 pickle 的 NumPy 压缩文件，可用 np.load 直接读取。每折的 index、query、support、part 顺序同 EXP-008。X 的维度依次为样本、names 中的配置和 TP/FP/FN。info 保存前三候选去重数量、交集/并集/分歧区 patch 数、支持前景 patch 数、反向候选分数最大差、首两名分差及支持正负有效性。delta 是九个候选 CRF 前与 008 的逐项计数差，diff 是原循环预测 CRF 前后与 008 的计数差。

area_* 分档策略和 surface_* 跨空间选择从已保存的候选计数复算。每对先按支持面积或预测分数生成索引，再取该方法对应的计数。不存在按真值取最大值。离线筛选不能替代未见样本确认。面积打乱只用于负对照。

## 服务器复跑

本轮在 2 号机 WORKII 实验根目录下的 exp009_verify_01 执行。原环境须有 area_e08b4be_01、exp003_tree_01、exp005_deep_01、exp007c_f01_01、exp008_adapt_01 和对应的 DINOv3、官方 GPU CRF 及权重。EXP-008 的 run_exp008.py、groups.py、四份计数和后两折快照为依赖。

将本目录脚本放入同一根目录下新的子目录，检查 worker.sh 中解释器和 GPU 编号，执行 `bash run.sh`。脚本按阶段等待，六个进程，两张卡平分。实跑时允许后续阶段读取已原子写完的记录，先后启动 prepare、evaluate、axis、expansion；计算逻辑相同。阶段脚本支持断点续跑。原始分区来自 008 的 D2 输入空间，支持图与查询图的候选验证采用原始、静态去偏、动态去偏三种空间。候选池按 τ 为 0.70、0.80、0.85，θ 为 0.16、0.10、0.05 排列。

- prepare.py 仅重建查询图分区、九个候选和正负证据。直接复用 008 保存的循环分数，重新检查完整候选池的计数以及反向候选分数。无需再运行反向 E0。运行时间不代表端到端推理耗时。
- methods.py 处理候选重排、投票、匹配入度权重和争议区修正。evaluate.py 执行 CRF 与评测。面积极小导致支持前景或背景在网格上消失时，依赖双侧证据的规则回退原循环。相同二值掩码只计算一次 CRF。
- surface.py 仅依赖 008 的计数和分数。axis.py 验证分轴选择及跨粒度投票。expansion.py 补充最大掩码、并集和只增加前景的规则。阶段间按网格逐字节比对，相同掩码复用 CRF 计数。
- beyond.py 使用附加的后六候选、邻域证据及核心区域否决规则。changes 记录对应变动区与真值的交集、背景误入和遗漏像素，按最近邻网格覆盖计算。area_three 依次选择 raw_direct、add2、upper，中档包含 5% 而不含 20%。三者分别对应 expansion.py 的 raw_pseudo、add2、upper。
- analyze.py --collect 汇总并复核每对计数。coverage.py 在服务器上额外诊断 patch 覆盖范围，cases.py 输出示例图。后两者依赖服务器逐样本数据，已经生成的表和图随包附带。

配置及统计约定见报告。所有实验均为冻结编码器、单支持图、无训练。服务器中间缓存和权重不进交付包。
