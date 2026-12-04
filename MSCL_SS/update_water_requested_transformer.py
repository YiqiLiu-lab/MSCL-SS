"""Verify and report the user-selected archived Transformer configuration."""
from pathlib import Path
import hashlib
import json
import shutil
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'MSCL_SS/results/water_matched_baselines_20261015'
SRC = ROOT / 'outputs/segment_contrast/runs/agtrup_transformer32_control_v1/Transformer'
OUT = BASE / 'transformer32_ff64_drop01_window96'
OUT.mkdir(exist_ok=True)
config = json.loads((SRC / 'config.json').read_text())
assert (config['d_model'], config['d_ff'], config['dropout'], config['seq_len'], config['seed']) == (32, 64, .1, 96, 42)
done = json.loads((SRC / 'done.json').read_text())
assert hashlib.sha256((SRC / 'model.pt').read_bytes()).hexdigest() == done['sha256']
p = pd.read_csv(SRC / 'test_predictions.csv')
reference = pd.read_csv(BASE / 'Transformer/predictions.csv')
assert np.array_equal(p.row_index, np.arange(31343, 44640))
assert np.array_equal(p.row_index, reference.row_index)
assert np.allclose(p.truth, reference.truth, atol=1e-7, rtol=0)
assert np.isfinite(p[['truth', 'prediction']]).all().all()
error = p.prediction.to_numpy() - p.truth.to_numpy()
metrics = dict(rmse=float(np.sqrt(np.mean(error**2))), mae=float(np.mean(abs(error))),
               r2=float(1 - np.sum(error**2)/np.sum((p.truth-p.truth.mean())**2)))
table = pd.read_csv(BASE / 'comparison.csv')
original = table[table.method == 'Transformer'].copy()
original['configuration'] = 'hidden64, FF128, dropout0.05, window96'
for key, value in metrics.items():
    table.loc[table.method == 'Transformer', key] = value
table.to_csv(OUT / 'comparison.csv', index=False)
original.to_csv(OUT / 'supplementary_original_transformer.csv', index=False)
shutil.copy2(SRC / 'test_predictions.csv', OUT / 'transformer_predictions.csv')
shutil.copy2(SRC / 'config.json', OUT / 'transformer_config.json')
(OUT / 'verification.json').write_text(json.dumps(dict(source=str(SRC), checkpoint_sha256=done['sha256'],
    endpoints_verified=True, truth_verified=True, test_count=len(p), metrics=metrics,
    selection='User-requested archived configuration; no retraining', original_report=str(BASE / 'report.html')),
    ensure_ascii=False, indent=2), encoding='utf-8')
intro = '<h1>污水七方法对比：指定Transformer配置</h1><p>Transformer：隐藏32、前馈64、dropout 0.1、窗口96，seed42。复用已完成实验，检查点哈希、13297个测试终点和真实值已核对。其他方法保持原结果。</p>'
scope = '<p>2022年12月至2023年1月，按时间70:30划分，预测T1_PO4。以下为单种子结果；MSCL-SS为v2联合微调版，不能与五种子冻结分支消融结果混用。各模型训练预算不同，测试区间曾用于探索。</p>'
supp = '<h2>补充：原Transformer配置</h2><p>原隐藏64、前馈128、dropout0.05、窗口96配置的结果保留如下。主表的排名仅针对指定配置，不代表优于全部已测试配置。</p>'
(OUT / 'report.html').write_text('<meta charset="utf-8"><style>body{font:16px Arial;max-width:1000px;margin:30px auto;line-height:1.6}td,th{padding:9px;border:1px solid #ddd}table{border-collapse:collapse}</style>' + intro + scope + table.to_html(index=False, float_format=lambda x:f'{x:.6f}') + supp + original.to_html(index=False, float_format=lambda x:f'{x:.6f}'), encoding='utf-8')
print(table.to_string(index=False))
print(OUT / 'report.html')
