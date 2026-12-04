"""打开本文件，修改下面的设置，然后点击 IDE 的“运行”即可。无需命令行参数。"""

# ====================== 只需修改这里 ======================
DATASET = "pta"             # "pta" / "gt" / "water"
MODE = "single"             # "single" 单模型；"ablation" 消融；"baseline" 对比；"all" 全部
SEED = 43                   # single 模式的随机种子
SEEDS = [42, 43, 44, 45, 46] # 其他模式的随机种子；先试跑可改成 [43]
METHOD = "full"             # single 默认运行完整模型
METHODS = None               # 其他模式默认跑整套；也可填 ["full", "no_contrast", "current_only"]
# baseline 现含 full/current_only/transformer/lstm/ridge/svr，以及原模型库的
# TCN、MSACNN、DLinear、PatchTST。仅跑新增方法：METHODS = ["TCN", "MSACNN", "DLinear", "PatchTST"]
# 原库 Transformer 用大写 "Transformer"；小写 "transformer" 是本地 SequenceBaseline，二者单独报告。

# 每个数据集分别设置覆盖项。None 表示沿用该数据集原参数，不会覆盖成统一参数。
# 默认历史训练轮数：PTA=40，GT=20，污水=20；当前分支均为80轮。
DATASET_OPTIONS = {
    "pta": {
        "data": None, "scales": None, "epochs": None,
        "current_epochs": None, "baseline_epochs": None,
        "lr": None, "batch_size": None, "dropout": None,
    },
    "gt": {
        "data": None, "scales": None, "epochs": None,
        "current_epochs": None, "baseline_epochs": None,
        "lr": None, "batch_size": None, "dropout": None,
    },
    "water": {
        "data": None, "scales": None, "epochs": None,
        "current_epochs": None, "baseline_epochs": None,
        "lr": None, "batch_size": None, "dropout": None,
        "start": "2022-12-01", "end": "2023-02-01", # UTC，结束日期不包含
    },
}
TRAIN_RATIO = 0.7            # 按时间划分训练/测试，不设验证集
THREADS = 1
SMOKE = False               # True 仅快速检查流程，不用于正式精度报告
DRY_RUN = False             # True 只检查数据与参数，不训练
OUTPUT_DIR = None           # None 自动创建新结果目录；也可填绝对路径
OPEN_REPORT = True          # 运行结束自动在浏览器打开曲线和结果报告
# =========================================================

from datetime import datetime
from pathlib import Path
import os
import subprocess
import sys

HOME = Path(__file__).resolve().parent


def build_command(python):
    if DATASET not in DATASET_OPTIONS:
        raise ValueError('DATASET 必须为 pta、gt 或 water')
    if MODE not in ['single', 'ablation', 'baseline', 'all']:
        raise ValueError('MODE 必须为 single、ablation、baseline 或 all')
    if OUTPUT_DIR:
        output = Path(OUTPUT_DIR).expanduser()
        if not output.is_absolute():
            output = HOME / output
    else:
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        output = HOME / 'results' / f'{DATASET}_{MODE}_{stamp}'
    entry = 'run_model.py' if MODE == 'single' else 'compare_experiments.py'
    cmd = [str(python), '-u', str(HOME / entry), '--dataset', DATASET,
           '--out', str(output), '--train-ratio', str(TRAIN_RATIO), '--threads', str(THREADS)]
    if MODE == 'single':
        cmd += ['--seed', str(SEED), '--method', METHOD]
    else:
        if not SEEDS:
            raise ValueError('SEEDS 不能为空')
        cmd += ['--suite', MODE, '--seeds', *map(str, SEEDS)]
        if METHODS:
            cmd += ['--methods', *METHODS]
    for key, value in DATASET_OPTIONS[DATASET].items():
        if value is not None:
            cmd.append('--' + key.replace('_', '-'))
            cmd.extend(map(str, value)) if isinstance(value, (list, tuple)) else cmd.append(str(value))
    if SMOKE:
        cmd.append('--smoke')
    if DRY_RUN:
        cmd.append('--dry-run')
    return cmd, output


def main():
    from runtime import ensure_runtime
    ensure_runtime()
    cmd, output = build_command(sys.executable)
    print(f'数据集：{DATASET}；运行模式：{MODE}', flush=True)
    print('自动加载该数据集参数，仅应用其 DATASET_OPTIONS 中非 None 的覆盖项。', flush=True)
    print(f'结果目录：{output}', flush=True)
    if SMOKE:
        print('注意：当前为短轮次流程检查，不是正式实验。', flush=True)
    subprocess.run(cmd, cwd=HOME, env=dict(os.environ, PYTHONUTF8='1'), check=True)
    print(f'运行完成。结果已保存到：{output}', flush=True)
    report=output/'report.html'
    if OPEN_REPORT and report.exists():
        import webbrowser
        webbrowser.open(report.resolve().as_uri())


if __name__ == '__main__':
    main()
