# MSCL-SS 实验代码

本目录整理自最新版“当前预测＋多尺度历史、残差软对比＋动态相容性”模型。`core/` 保留已验证的网络与损失实现；两个入口共用同一训练流程。原项目与原结果未改动。

## 运行入口

**直接点击运行：打开 `run.py`，修改顶部 `DATASET`（pta/gt/water）和 `MODE`，点击 IDE 的运行按钮即可，不需要传命令行参数。** 默认 PTA、完整模型、种子43、正式训练预算。参数覆盖在 `DATASET_OPTIONS` 中按数据集分别填写，None 保留各自默认值。每次自动新建结果目录，运行结束自动绘图；`MODE="ablation"` 跑消融，`"baseline"` 跑对比，`"all"` 两者都跑。

2026-10-12 核查：PTA SVR 恢复原实验配置 `C=100, gamma=0.1, epsilon=0.05`，不再继承其他数据集的通用配置。可通过 `--svr-c`、`--svr-gamma`、`--svr-epsilon`、`--ridge-alpha` 显式设置，结果协议保存实际参数。GT/污水默认不变。新的五种子完整对比及消融见 `results/pta_reviewed_summary_20261012/report.html`，代码核查和解释见同目录 `analysis.md`。所有方法均保留，主文与补充表应按代表性组织，不能按结果差距删选。

模型来源：`--methods Transformer`（大写）直接调用原库 `models/Transformer/model_arch.py` 的 `soft_sensor` 编码器分支；`--methods transformer`（小写）调用本地 `core/model.py::SequenceBaseline`。二者不能混称同一实现。原库结构仍采用本项目的数据划分、标准化和训练预算，不代表复现原库默认实验。

每轮结束后控制台显示训练集 RMSE、MAE、R² 和学习率，均为原始输出单位；当前分支和历史分支分别显示进度。指标在全部训练窗口上计算，会增加一些评估时间；不使用测试集选轮次。每轮同步更新模型目录下的 `training_progress.csv`，完整 JSON 日志仍保存。运行结束自动打开 `report.html`，集中展示测试指标、训练指标曲线、预测曲线、散点图和误差分布。若不需要自动打开浏览器，将 `run.py` 顶部 `OPEN_REPORT=False`，图片及报告仍正常保存。

在本目录打开终端。已有环境可直接用工作区 `work/venv/Scripts/python.exe`；若默认 Python 没有 torch，入口会尝试该环境。换电脑先安装 `requirements.txt`。

```powershell
# 运行完整模型，自动加载该数据集参数
python run_model.py --dataset pta --seed 43 --out results/pta_full43
python run_model.py --dataset gt --seed 43 --out results/gt_full43
python run_model.py --dataset water --seed 43 --out results/water_full43

# 五种子消融 / 方法对比 / 两者一起
python compare_experiments.py --dataset pta --suite ablation --seeds 42 43 44 45 46 --out results/pta_ablation
python compare_experiments.py --dataset gt --suite baseline --seeds 42 43 44 45 46 --out results/gt_comparison
python compare_experiments.py --dataset water --suite all --seeds 42 43 44 45 46 --out results/water_all

# 可选择少量方法。每个种子自动先训练所需的当前分支
python compare_experiments.py --dataset pta --methods full no_contrast current_only --seeds 43 --out results/pta_three

# 仅检查数据/配置；或快速检查训练与绘图（smoke 不用于报告精度）
python run_model.py --dataset water --dry-run --out results/water_audit
python compare_experiments.py --dataset pta --suite all --seeds 43 --smoke --out results/pta_smoke_new

# 重新绘图；examples 是已完成的历史五种子实验，不是本次重新训练
python visualize_results.py --results examples/water
```

默认顺序运行，CPU 单线程，可用 `--threads` 更改。配置或源码改变后请使用新的 `--out`，防止混用旧权重。相同配置再次执行会核验并复用完成的模型；未完成的模型从头训练。不要同时向同一输出目录启动两组任务。

## 三套独立参数

### 新增原模型库对比方法

`MODE="baseline"` 或 `--suite baseline` 现在自动加入 **TCN、MSACNN、DLinear、PatchTST**，连同原六种方法共10组。模型直接调用此前 `Industrial-Time-Series-Soft-Sensor` 的注册包，不改动原库结构。消融套件仍保持七组。

四种方法共用该数据集的 baseline 训练配方、最长历史窗口、训练标准化和测试时刻；默认80轮，PTA学习率0.001、GT/污水0.0003。TCN沿用库默认通道[16,32,64]与卷积核4；MSACNN沿用输出通道[5,8,10,12]；DLinear移动平均25；PatchTST使用隐藏64、前馈128、4头、2层、patch长度8（不超过窗口）、步长4。这些是统一协议下的接入设置，不代表每个方法已经分别调优。

具体架构参数保存在每个方法子目录的 `library_config.json`，训练参数在 `config.json`；每轮训练指标、权重重载检查、逐点预测和图表与其他方法一致。`protocol.json` 记录原库源码哈希。完整模型有额外当前分支预训练，不能声称所有模型总计算预算相同。

原库需要与 `MSCL_SS` 目录并列；若放在其他位置，在运行前设置环境变量 `INDUTS_REPO` 指向原库根目录。代码压缩包不包含整份外部模型库；换电脑还需要该库及其依赖。仅跑新增模型可在 `run.py` 设置 `MODE="baseline"`、`METHODS=["TCN","MSACNN","DLinear","PatchTST"]`。

`examples/library_pta_s43/report.html` 附有种子43的完整模型与四个新增方法的正式预算初步对比（不是短轮次检查）。这份结果仅用于查看接入后的运行效果，尚未分别调参或完成多种子确认。

|参数|PTA|GT2011|污水|
|---|---:|---:|---:|
|输入 / 输出|17 / Column18|9 / NOX|8 / T1_PO4|
|历史窗口（采样点）|4、8、16|12、24、48|9、46、96|
|当前分支轮数|80|80|80|
|历史分支轮数|40|20|20|
|当前学习率|0.001|0.0003|0.0003|
|历史学习率|0.0003|0.0003|0.0003|
|batch size|32|64|64|
|历史 dropout|0.1|0.1|0.05|
|历史 weight decay|0.001|0.001|0.0005|
|当前每轮样本|全部|全部|4096|
|历史每轮样本|全部|2048|2048|
|窗口软对比权重|0.005|0.005|0.001|
|跨尺度对比权重|0.001|0.001|0.0002|
|辅助梯度比例上限|0.2|0.2|0.05|
|辅助任务开始 / 渐增|2 / 3|2 / 3|5 / 5|
|历史残差幅度上限（标准化单位）|0.15|0.15|本种子训练残差绝对值90%分位数，截断到[0.3,2]|
|历史残差正则权重|0.1|0.1|0.01|

共同设置：隐藏64、4头、片段内/片段间各1层、前馈128、每尺度3段、重采样8点；温度0.2、EMA0.99；片段对比1e-5、重建0.0005、对齐1e-5。完整参数在 `presets/*_full.json` 和 `*_current_only.json`。运行后的 `config.json` 才是含覆盖项、路径及污水校准值的实际配置。

对比中的普通 Transformer/LSTM 使用各数据集当前分支的训练配方，但读取该数据集最长窗口：隐藏64、2层、4头（Transformer）、前馈128、dropout0.05、80轮。它们是本目录自带的实现，不能冒称为旧 GitHub 项目对比结果。Ridge 使用当前变量，alpha=1；SVR 使用当前变量，RBF、C=10、epsilon=0.05、gamma=scale，标签与输入均按训练集标准化。传统方法全量拟合；神经模型预算分别保存，并非等计算量对照。

## 改数据与参数

数据文件不复制进代码包。默认路径在 `settings.py`，可用 `--data "文件路径"` 覆盖，列名须匹配该案例。PTA 使用后续260行的 `pta(1).xlsx`；GT 使用 `gt_2011.csv`；污水默认 **2022-12-01至2023-02-01（UTC，左闭右开）**，即最新五种子消融区间，不是此前3月或10月案例。切月份：`--start 2022-10-01 --end 2022-11-01`。

```powershell
python run_model.py --dataset gt --scales 12 24 48 --epochs 30 --lr 0.0002 --out results/gt_trial
python run_model.py --dataset pta --config my_parameters.json --out results/pta_trial
```

`--epochs/--lr/--dropout/--batch-size` 仅覆盖历史分支。当前分支用 `--current-epochs`，普通时序对比用 `--baseline-epochs`；其余分支参数通过 JSON 分区覆盖，例如：

```json
{
  "history": {"learning_rate": 0.0002, "quality_weight": 0.005},
  "current": {"learning_rate": 0.001},
  "baseline": {"dim": 32, "ff_multiplier": 2, "dropout": 0.1}
}
```

省略的参数继续使用相应数据集默认值。数据路径、尺度、种子与划分用专门的 CLI 参数，不在 JSON 内修改。高级架构选项保留原实现，常规实验建议只改数值超参数。

## 数据和算法流程

1. 读取原始数据；污水按 UTC 筛选区间，并检查2分钟连续采样。PTA/GT按原行序，时间单位不作额外推断。
2. 默认按时间70%训练、30%测试，没有验证集；`--train-ratio` 可改。均值标准差只在训练原始行拟合。
3. 在训练和测试各自内部构造历史窗口，不跨划分边界；所有方法统一去掉各区间前 `最大窗口−1` 个目标。当前分支也使用同一批目标时刻。
4. 先训练当前分支并冻结。它是仅输入一个当前观测 token 的 Transformer，不承担时间序列编码。
5. 各尺度历史学习3个连续片段，重采样后经片段内、片段间 Transformer 编码，再融合尺度特征。预测为当前基准加受限历史输出。
6. 同时训练片段对比、残差/动态相容性软对比、跨尺度对比及重建/对齐。EMA教师提供关系目标，标签只在训练使用。动态相容性是历史统计特征的相容程度，不是已知机理约束。
7. 固定最终轮次；全部请求的模型训练完再统一测试，输出原始单位 MAE/RMSE/R²、逐点预测、跨种子均值与样本标准差，以及相对完整模型的配对差值。

## 七组消融

|名称|改变内容|
|---|---|
|full|完整模型|
|fixed_segments|保留原多尺度，每尺度改为等长3段；纯分段消融|
|no_dynamic_compatibility|保留残差软关系，取消动态相容性权重|
|no_contrast|关闭片段、窗口、跨尺度对比；保留重建与对齐|
|no_contrast_no_alignment|再关闭对齐损失|
|no_auxiliary_losses|再关闭重建损失；保留预测和残差正则|
|current_only|仅冻结前训练的当前分支|

关闭损失不删除相应网络参数；其他参数与同种子完整模型一致。单一长度4窗口同时改变观察范围与尺度数量，不列为纯分段消融。

## 输出和已有结果

每个实验输出 `protocol.json`、`data_audit.json`、`metrics.csv`、`summary.csv`、`rmse_by_seed.csv`、`paired_differences.csv`；每个种子/方法含配置、权重、日志、逐点预测；`figures/` 含误差条、逐点预测、散点、误差分布与损失曲线（PNG和SVG）。单种子标准差为空，不伪造为已知波动为零。损失图显示原始损失，权重见配置。

`examples/pta`、`examples/gt`、`examples/water` 是既有五种子结果副本，包含原报告与校验记录，不能与 smoke 的低轮次结果混用。它们显示完整模型并非所有案例或模块均最优，应如实报告。PTA存在跨训练/测试重复记录，数据审计会记录；原案例已经经历多轮探索，不是新的盲测。五种子表示训练随机性，不代表五个独立工业工况。
