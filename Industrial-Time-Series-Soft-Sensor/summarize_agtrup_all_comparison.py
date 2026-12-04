"""Verify full-range predictions and summarize monthly generalization."""
from pathlib import Path
import json,shutil,importlib.metadata
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import run_agtrup_all_comparison as b

def main():
    root=b.ROOT;table=pd.read_csv(root/'metrics.csv');raw,x,y,ids,mean,std=b.data()
    proto=json.loads((root/'protocol.json').read_text());audit=json.loads((b.OLD/'data_audit.json').read_text())
    assert b.sha(b.OLD/'subset.csv')==proto['source_sha256']
    assert b.sha(Path(b.__file__))==proto['runner_sha256']
    assert b.sha(b.HOME/'run_agtrup_timemixer_pdm.py')==proto['adapter_sha256']
    for rel,h in proto['source_hashes'].items():assert b.sha(b.HOME/rel)==h
    for name in b.NAMES:
        done=json.loads((root/name/'done.json').read_text());assert done['epochs']==40 and b.sha(root/name/'model.pt')==done['sha256']
    groups=[];monthly=[]
    for r in table.to_dict('records'):
        name=r['model'];p=b.OLD/f"{name.removeprefix('existing_')}_test_predictions.csv" if name.startswith('existing_') else root/f"{name.removeprefix('InduTS_')}_test_predictions.csv"
        f=pd.read_csv(p);assert np.array_equal(f.row_index,ids[1]);assert np.allclose(f.truth,raw.T1_PO4.iloc[ids[1]],atol=1e-5)
        for k,v in b.score(f.truth.to_numpy(),f.prediction.to_numpy()).items():assert np.isclose(v,r[k],atol=1e-8)
        for label,mask in [('below2',f.truth<2),('atleast2',f.truth>=2)]:
            ff=f[mask];groups.append(dict(model=name,group=label,rows=len(ff),**b.score(ff.truth.to_numpy(),ff.prediction.to_numpy())))
        for month,ff in f.groupby(f.date.str[:7]):
            monthly.append(dict(model=name,month=month,rows=len(ff),**b.score(ff.truth.to_numpy(),ff.prediction.to_numpy())))
    pd.DataFrame(groups).to_csv(root/'concentration_groups.csv',index=False)
    pd.DataFrame(monthly).to_csv(root/'monthly_metrics.csv',index=False)
    rng=np.random.default_rng(42);seen=np.unique(np.concatenate([rng.choice(ids[0],8192,replace=False) for _ in range(40)]))
    coverage=dict(training_pool_windows=len(ids[0]),sampled_window_presentations=40*8192,external_unique_windows=len(seen),external_unique_fraction=len(seen)/len(ids[0]),note='All time ranges in training pool; fixed-budget sampling, not 40 complete passes. Existing-model Torch sampler has different draws.')
    b.dump(root/'sampling_coverage.json',coverage)
    b.dump(root/'final_verification.json',dict(models=len(table),same_test_endpoints=len(ids[1]),raw_truth_verified=True,metrics_recomputed=True,source_hashes_verified=True))
    b.dump(root/'environment.json',{n:importlib.metadata.version(n) for n in ['torch','numpy','pandas','einops','PyYAML']})
    snapshot=root/'source_snapshot';snapshot.mkdir(exist_ok=True)
    for n in ['run_agtrup_all_comparison.py','run_agtrup_comparison.py','run_agtrup_timemixer_pdm.py','evaluate_agtrup_all.py','summarize_agtrup_all_comparison.py']:shutil.copy2(b.HOME/n,snapshot/n)
    labels={'existing_full':'Ours: full','existing_supervised':'Ours: supervised','existing_transformer':'Existing Transformer','existing_ridge':'Ridge','InduTS_TimeMixer':'TimeMixer: PDM restored'}
    fig,ax=plt.subplots(figsize=(10,6));bars=ax.barh([labels.get(n,n.replace('InduTS_','')) for n in table.model],table.RMSE,color=['#dd8b30' if n=='existing_full' else '#4d82ac' for n in table.model])
    ax.invert_yaxis();ax.bar_label(bars,fmt='%.4f',padding=4);ax.set_xlim(0,table.RMSE.max()*1.18);ax.set_xlabel('Test RMSE (original units; lower is better)');ax.set_title('Agtrup full range | chronological 70/30 | seed 42 | fixed budget')
    fig.tight_layout();fig.savefig(root/'comparison.png',dpi=180);fig.savefig(root/'comparison.pdf');plt.close(fig)
    mm=pd.DataFrame(monthly);fig,ax=plt.subplots(figsize=(10,5))
    for name in ['existing_full','existing_supervised','existing_transformer','InduTS_TCN','InduTS_MSACNN','InduTS_TimeMixer']:
        q=mm[mm.model==name];ax.plot(q.month,q.RMSE,marker='o',label=labels.get(name,name.replace('InduTS_','')))
    ax.set_ylabel('RMSE');ax.set_title('Test error by month (December is a partial month)');ax.legend(fontsize=8,ncol=2);ax.grid(alpha=.2);fig.tight_layout();fig.savefig(root/'monthly.png',dpi=180);plt.close(fig)
    scores=table.set_index('model').RMSE;gain=100*(scores['existing_supervised']-scores['existing_full'])/scores['existing_supervised']
    lines=['# 全量污水数据：固定预算对比实验','',
        f'全量{len(raw)}行，2021-08-01至2023-07-31；目标T1_PO4，原8个输入。训练367920行（至2022-12-24），测试157680行（2022-12-25起）。无验证集、无早停，固定40轮、seed42、最终轮权重。',
        f'训练窗口{len(ids[0])}，测试窗口{len(ids[1])}；多尺度12/44/75点，外部模型75点历史，共同起点84点。窗口不跨分区；标准化和窗口依据均来自训练段。',
        f'每轮随机抽8192个训练窗口，合计327680次样本呈现。外部模型实际覆盖{len(seen)}个不同训练窗口（{coverage["external_unique_fraction"]:.1%}）。这是全时段训练池的固定预算抽样实验，不是每轮遍历全部训练样本。测试不抽样。',
        '学习率0.0003、AdamW、weight_decay0.0005、batch64、梯度裁剪1。与10月实验统一训练预算，但窗口与测试区间不同；两次RMSE不可直接作为数据量收益的因果证据。原模型和原Transformer均在本轮重新训练。','',
        '|模型|RMSE↓|MAE↓|R²↑|','|---|---:|---:|---:|']
    for r in table.to_dict('records'):lines.append(f"|{r['model']}|{r['RMSE']:.6f}|{r['MAE']:.6f}|{r['R2']:.6f}|")
    lines+=['',f'完整模型相对同骨干仅监督模型的RMSE降低幅度：{gain:.2f}%（负值表示更差）。',
        '', '## 本轮结论','',
        '- MSACNN的总体RMSE最低（0.335496）；GitHub Transformer的总体MAE最低（0.217539）。不同指标排序不完全一致。',
        '- 完整模型RMSE为0.362361，仅监督版本为0.356554；完整模型误差高约1.63%，本轮没有整体增益。完整模型与仅监督之差包含全部辅助任务，不是单独一项对比损失的因果效果。',
        '- 按月比较，完整模型仅在2023年5月、6月略优于同骨干仅监督，其余测试月份更差。2022年12月仅为月末7天，不是完整月。',
        '- 所有模型在2023年5月至7月误差普遍升高；后续应检验跨工况关系是否可靠、局部动态是否保留充分，不能仅靠增加训练轮数假定会解决。该建议是待验证假设。',
        '- 浓度≥2的4375个样本中，完整模型RMSE为1.287025，略好于仅监督的1.297963，但仍差于MSACNN的1.159320。',
        '', '## 限制与实现说明','',
        '- 单种子初筛，尚未分别调优；历史测试数据已在以前实验中查看过，并非独立盲测。',
        '- TimeMixer采用明确修正版：调用PDM混合模块，再做末端回归；未将仓库遗漏PDM的分支作为完整TimeMixer。',
        '- iTransformer、MSACNN均为该仓库的软测量适配实现，不宣称官方原论文复现。TCN有效感受野43点，虽然输入75点，其实际历史利用范围不同。',
        '- 外部模型与原模型训练样本池、每轮数量相同，但NumPy/Torch抽样器导致每轮样本及顺序不完全相同。',
        '- 外部7模型全部冻结后先行推断；原3模型全部冻结后统一评估。测试推断开始后本轮未修改任何训练参数。',
        '- 质量变量不作为输入；控制变量可能间接包含质量反馈。浓度2仅用于诊断分组，不代表排放标准。',
        '', '## 复现','',
        '先在outputs/segment_contrast运行原模型，再在本仓库运行外部模型；训练可同时进行，所有训练完成后评估外部模型。',
        '```text','python run_agtrup_7030.py --all-data','python run_agtrup_all_comparison.py --train-only','python evaluate_agtrup_all.py','python summarize_agtrup_all_comparison.py','```']
    (root/'REPORT_CN.md').write_text('\n'.join(lines),encoding='utf-8');print(table.to_string(index=False));print('contrast gain%',gain,'coverage',coverage)

if __name__=='__main__':main()
