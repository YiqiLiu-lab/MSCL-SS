# GT2011：PTA 对比方法加 GRU 和 ExtraTrees

运行 `run_gt_final_suite.py` 可续跑训练、核验汇总并打开 HTML 报告。
默认输出目录是 `results/gt_final_suite_20261014`。已有训练只在协议及权重哈希核验通过后复用。

## 方法和数据

主表：SVR、LSTM、Transformer、TCN、GRU、ExtraTrees、当前状态分支、完整 MSCL-SS。
Transformer、TCN 使用此前模型库架构；LSTM 沿用 PTA 对比中的本地 SequenceBaseline 实现；GRU 为本地单层 GRU；SVR、ExtraTrees 为 sklearn。
完整 MSCL-SS 保留原模型结构，当前分支仍为单 token Transformer 回归器，未改为 MLP。所有对比与辅助损失权重保持正数。

GT2011 使用 9 个输入变量和 NOX 输出，共 7411 行，按时间 70:30 划分。训练/测试原始记录为 5187/2224，统一有效终点数为 5140/2177。
所有序列基线窗口 48，MSCL-SS 使用 12/24/48 多尺度。静态模型仅使用当前输入，但评估终点相同。标准化仅拟合对应训练部分；窗口不跨分区边界。

## 参数选择和重训

外层训练数据再按时间 80:20 分为 4149 行内层训练和 1038 行验证；对应有效样本 4102/991。
当前分支与 LSTM 分别搜索隐藏维度 32/64、学习率 0.0003/0.001，共 4 组，每组 80 轮。
先按内部验证 RMSE 选定当前分支及轮次，再搜索 4 组完整历史分支参数，每组 40 轮、每轮最多 2048 个训练窗口。
历史分支搜索学习率、残差上限、残差惩罚和辅助权重倍率，具体配置写入 protocol.json。只允许所有训练阶段已启用的检查点参与完整模型选择。
参数与轮次选定后，在全部外层训练区间按种子 42—46 重训；不再根据测试结果调整配置。

SVR、Transformer、TCN、GRU、ExtraTrees 已按相同分区、内部验证、公共测试终点及五种子协议完成，核验原始脚本、配置、检查点哈希后复用。
MSCL-SS 有两个阶段各 4 组搜索，因此其总计算预算与单阶段基线不完全相同。
该测试区间存在以往探索历史，不应称为全新盲测。

## 结果文件

- metrics.csv：8 方法 × 5 种子的原始单位测试指标。
- summary.csv / paper_table.csv / table.tex：均值、样本标准差和论文表格。
- selected_parameters.csv / validation_search.csv：选定参数和全部候选验证结果。
- frozen_checkpoints.json / verification.json：检查点及预测核验。
- paired_comparisons.csv：逐种子对照完整模型。
- figures/gt_prediction_comparison.png：固定 seed42 的 8 面板完整测试序列。
- figures/gt_intermediate_states.png：同一完整模型真实尺度权重与分段边界。
- figures/training_curves.png：训练和验证过程。
- additional_archived_results.csv：保留此前 MLP、PatchTST 和旧版完整模型结果，避免遗漏已评估方法。

中间状态用于说明模型计算行为，不直接等价于工艺阶段或因果贡献。五种子的标准差衡量固定划分下的训练随机性；SVR 的零标准差来自确定性计算。
