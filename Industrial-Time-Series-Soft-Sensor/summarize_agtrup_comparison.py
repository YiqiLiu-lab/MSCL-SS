"""Verify exports, document implementation caveats, and render comparisons."""
from pathlib import Path
import json,shutil,importlib.metadata
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import run_agtrup_comparison as base

def main():
    root=base.ROOT;table=pd.read_csv(root/'metrics.csv')
    extra=json.loads((root/'TimeMixer_PDM/metrics.json').read_text())
    table=pd.concat([table,pd.DataFrame([dict(model='TimeMixer_PDM_corrected',**extra)])],ignore_index=True).sort_values('RMSE')
    table.to_csv(root/'combined_metrics.csv',index=False)
    raw,x,y,ids,mean,std=base.data();groups=[]
    for r in table.to_dict('records'):
        name=r['model']
        if name.startswith('existing_'):file=base.OLD/f"{name.removeprefix('existing_')}_test_predictions.csv"
        elif name=='TimeMixer_PDM_corrected':file=root/'TimeMixer_PDM/test_predictions.csv'
        else:file=root/f"{name.removeprefix('InduTS_')}_test_predictions.csv"
        f=pd.read_csv(file);assert np.array_equal(f.row_index,ids[1])
        assert np.allclose(f.truth,raw.T1_PO4.iloc[ids[1]],atol=1e-5)
        for k,v in base.score(f.truth.to_numpy(),f.prediction.to_numpy()).items():assert np.isclose(v,r[k],atol=1e-8)
        for label,mask in [('below2',f.truth<2),('atleast2',f.truth>=2)]:
            ff=f[mask];groups.append(dict(model=name,group=label,rows=len(ff),**base.score(ff.truth.to_numpy(),ff.prediction.to_numpy())))
    pd.DataFrame(groups).to_csv(root/'concentration_groups.csv',index=False)
    protocol=json.loads((root/'protocol.json').read_text())
    assert base.sha(base.OLD/'subset.csv')==protocol['source_sha256']
    assert base.sha(base.HOME/'run_agtrup_comparison.py')==protocol['runner_sha256']
    for rel,h in protocol['source_hashes'].items():assert base.sha(base.HOME/rel)==h
    snap=root/'source_snapshot';snap.mkdir(exist_ok=True)
    for name in ['run_agtrup_comparison.py','run_agtrup_timemixer_pdm.py','summarize_agtrup_comparison.py']:
        shutil.copy2(base.HOME/name,snap/name)
    base.dump(root/'environment.json',{n:importlib.metadata.version(n) for n in ['torch','numpy','pandas','einops','PyYAML']})
    base.dump(root/'final_verification.json',dict(exports_verified=len(table),same_test_rows=len(ids[1]),source_unchanged=True,architecture_hashes_unchanged=True))
    labels={'existing_full':'Ours: full','existing_supervised':'Ours: supervised','existing_transformer':'Existing Transformer','existing_ridge':'Ridge','TimeMixer_PDM_corrected':'TimeMixer: PDM restored','InduTS_TimeMixer':'TimeMixer: repository branch*'}
    fig,ax=plt.subplots(figsize=(10,6))
    names=[labels.get(n,n.replace('InduTS_','')) for n in table.model]
    colors=['#e58a31' if n=='existing_full' else '#b9bdc3' if n=='InduTS_TimeMixer' else '#4d82ac' for n in table.model]
    bars=ax.barh(names,table.RMSE,color=colors);ax.invert_yaxis();ax.bar_label(bars,fmt='%.4f',padding=4)
    ax.set_xlim(0,table.RMSE.max()*1.2);ax.set_xlabel('Test RMSE (original units; lower is better)')
    ax.set_title('Agtrup October 2022 | chronological 70/30 | seed 42 | 40 epochs')
    fig.text(.01,.01,'* Repository TimeMixer soft-sensor branch omits PDM; report separately. Fixed-budget exploratory comparison.',fontsize=8)
    fig.tight_layout(rect=(0,.035,1,1));fig.savefig(root/'comparison.png',dpi=180);fig.savefig(root/'comparison.pdf');plt.close(fig)
    lines=['# 污水数据：外部软测量模型对比','',
        '2022年10月，目标 T1_PO4，原8个过程输入。按时间70%训练、30%测试，无验证集；训练15469个候选窗口，测试6541个共同预测时刻，窗口不跨分区。',
        '外部模型统一152点输入、seed=42、40轮、每轮8192个训练样本、batch=64、AdamW、学习率0.0003、weight_decay=0.0005、梯度裁剪1。标准化仅拟合训练集。所有模型最终轮权重冻结后测试。',
        '现有模型结果复用前一轮已核验的同区间实验；训练样本数和抽样规则相同，但旧入口使用Torch随机抽样，新入口使用NumPy，因此不保证每轮抽到完全相同的样本。','',
        '|模型|RMSE|MAE|R²|','|---|---:|---:|---:|']
    for r in table.to_dict('records'):lines.append(f"|{r['model']}|{r['RMSE']:.6f}|{r['MAE']:.6f}|{r['R2']:.6f}|")
    lines+=['','## 本轮结论','',
        '- TCN整体RMSE最低（0.327855），MSACNN次之（0.348232）；我们的原模型为0.405151，本轮未超过这些基线。',
        '- 我们的完整模型相比同骨干仅监督版本RMSE降低约9.8%，但这不等于优于其他架构，也不能仅据完整模型/仅监督两组把全部收益归因于单项对比损失。',
        '- 两种Transformer整体RMSE接近（0.361916/0.363385）。原Transformer基线在浓度≥2的162个样本上RMSE为0.679424，优于本轮TCN的0.859550及我们模型的0.961399。',
        '- TCN和MSACNN的成绩提示局部动态特征值得进一步验证；这是后续实验假设，不能由当前结果直接证明原模型分段丢失信息。',
        '- 后续优先进行相同骨干的局部卷积/近期残差消融、再验证对比学习，并使用新增独立区间或训练内部时间验证选择参数。','',
        '## 参数审查','','参数总数包含实例化但不参与软测量前向的模块；有梯度参数数更接近本任务实际训练容量。','',
        '|模型|总参数|本次探测有梯度参数|','|---|---:|---:|']
    for r in json.loads((root/'parameter_audit.json').read_text()):lines.append(f"|{r['model']}|{r['total_parameters']}|{r['parameters_with_gradient']}|")
    lines+=['','## 实现审查与限制','',
        '- TimeMixer：仓库soft_sensor分支遗漏pdm_blocks，原版仅作实现诊断；TimeMixer_PDM_corrected显式接通全部混合块，再取末端回归。训练前验证各混合块收到非零梯度。论文主表不应把遗漏模块的原版当作完整TimeMixer。',
        '- iTransformer：仓库软测量头选择最后一个隐特征坐标，再对变量作线性回归；此处保留仓库实现，不宣称原论文官方复现。',
        '- MSACNN：源码说明其为适配版本、部分池化处理与论文设置不同，且未达到最优性能。此处统一StandardScaler，保留模型内部归一化。',
        '- TCN默认3层、核宽4的理论感受野为43点，虽然提供152点输入，末端实际仅利用最近43点；模型实际可利用的历史范围不同。',
        '- Transformer仓库版采用卷积嵌入、正弦位置编码、线性输出头，与现有基线的线性嵌入、可学习位置编码及MLP输出头不同，分别保留。',
        '- 固定预算、单种子初筛，没有为每个模型分别调参，参数量不同；不能据此宣称普遍优越。历史测试集已多次查看，正式论文需新增独立评估或滚动时间评估。',
        '- 浓度2只是诊断分组阈值，不是排放标准。',
        '', '## 复现','',
        '使用已有work/venv/Scripts/python.exe，依次运行：',
        '```text','python run_agtrup_comparison.py','python run_agtrup_timemixer_pdm.py','python run_agtrup_timemixer_pdm.py --evaluate','python summarize_agtrup_comparison.py','```']
    (root/'REPORT_CN.md').write_text('\n'.join(lines),encoding='utf-8');print(table.to_string(index=False))

if __name__=='__main__':main()
