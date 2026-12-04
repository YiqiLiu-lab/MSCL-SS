"""Audit and visualize the final GT comparison; no model selection here."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from gt_final_suite import OUT, SEEDS, b, MultiScaleSegmentTransformer

ORDER=['SVR','LSTM','Transformer','TCN','GRU','ExtraTrees','Current-state baseline','MSCL-SS']
DIR={'Current-state baseline':'current','MSCL-SS':'full'}

def display(summary):
    result=pd.DataFrame({'Method':summary.method})
    for key in ['rmse','mae','r2']:
        result[key.upper()]=[f'{m:.4f} ± {s:.4f}' for m,s in zip(summary[key+'_mean'],summary[key+'_std'])]
    return result

def main():
    torch.set_num_threads(1)
    figdir=OUT/'figures';figdir.mkdir(exist_ok=True)
    table=pd.read_csv(OUT/'metrics.csv');summary=pd.read_csv(OUT/'summary.csv')
    assert len(table)==40 and set(table.method)==set(ORDER)
    assert all(set(g.seed)==set(SEEDS) for _,g in table.groupby('method'))
    frames={};audit=[];ids=np.arange(5234,7411)
    manifest=b.read(OUT/'frozen_checkpoints.json')
    for method in ORDER:
        for seed in SEEDS:
            key=DIR.get(method,method)
            rec=manifest[f'{key}/{seed}']
            assert b.sha(rec['checkpoint'])==rec['sha256']
            f=pd.read_csv(OUT/key/f'seed_{seed}'/'predictions.csv')
            assert np.array_equal(f.row_index,ids) and np.isfinite(f.to_numpy()).all()
            row=table[(table.method==method)&(table.seed==seed)].iloc[0]
            for k,v in b.calc(f.truth.to_numpy(),f.prediction.to_numpy()).items():
                assert np.isclose(row[k],v,atol=1e-9)
            if seed==42:frames[method]=f
            audit.append(dict(method=method,seed=seed,checkpoint_verified=True,metrics_verified=True))
    for f in frames.values():assert np.allclose(f.truth,frames['MSCL-SS'].truth)
    params=[];search=[]
    for key in ['current','history','LSTM','SVR','Transformer','TCN','GRU','ExtraTrees']:
        source=OUT if key in ['current','history','LSTM'] else b.OUT
        record=b.read(source/key/'selection.json');chosen=record['chosen']
        params.append(dict(stage=key,config=json.dumps(chosen['config']),selected_epoch=chosen['best_epoch'],validation_rmse=chosen['validation']['rmse']))
        for c in record['candidates']:
            search.append(dict(stage=key,candidate=c['index'],config=json.dumps(c['config']),selected_epoch=c['best_epoch'],validation_rmse=c['validation']['rmse']))
    pd.DataFrame(params).to_csv(OUT/'selected_parameters.csv',index=False)
    pd.DataFrame(search).to_csv(OUT/'validation_search.csv',index=False)
    ref=table[table.method=='MSCL-SS'].set_index('seed');pairs=[]
    for method in ORDER[:-1]:
        other=table[table.method==method].set_index('seed');delta=other.rmse-ref.rmse
        pairs.append(dict(method=method,mean_rmse_minus_MSCL_SS=delta.mean(),MSCL_SS_better_seeds=int((delta>0).sum())))
    pd.DataFrame(pairs).to_csv(OUT/'paired_comparisons.csv',index=False)
    d=display(summary);d.to_csv(OUT/'paper_table.csv',index=False)
    lines=[r'\begin{table}[t]',r'\centering',r'\caption{GT2011 test results (mean $\pm$ standard deviation over five random seeds).}',r'\label{tab:gt_comparison}',r'\resizebox{\columnwidth}{!}{%',r'\begin{tabular}{lccc}',r'\toprule',r'Method & RMSE & MAE & $R^2$ \\',r'\midrule']
    for row in d.itertuples(index=False):lines.append(' & '.join(str(v).replace('±',r'$\pm$') for v in row)+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}}',r'\end{table}']
    (OUT/'table.tex').write_text('\n'.join(lines),encoding='utf-8')
    # Previously evaluated methods remain visible, including stronger references.
    previous=pd.read_csv(b.OUT/'summary.csv')
    extra=previous[previous.method.isin(['MLP','PatchTST','MSCL-SS (fixed)','Current branch (fixed)'])]
    extra.to_csv(OUT/'additional_archived_results.csv',index=False)
    plt.rcParams.update({'font.family':'Times New Roman','font.size':10,'svg.fonttype':'none'})
    fig,ax=plt.subplots(figsize=(7.2,4.6))
    ax.barh(summary.method,summary.rmse_mean,xerr=summary.rmse_std,capsize=3,
            color=['#dc523c' if m=='MSCL-SS' else '#417eaa' for m in summary.method])
    ax.invert_yaxis();ax.set_xlabel('Test RMSE (mean ± sample SD)');ax.grid(axis='x',alpha=.2)
    fig.tight_layout()
    for ext in ['png','pdf','svg']:fig.savefig(figdir/f'rmse.{ext}',dpi=250,bbox_inches='tight')
    plt.close(fig)
    fig,axes=plt.subplots(3,2,figsize=(10.5,9))
    for row,(stage,variant) in enumerate([('current','transformer'),('history','full'),('LSTM',None)]):
        for candidate in range(4):
            folder=OUT/stage/'selection'/f'candidate_{candidate}'
            if variant is None:
                f=pd.read_csv(folder/'training.csv');y=f.validation_rmse
            else:
                f=pd.read_csv(folder/variant/'training_progress.csv')
                ck0=torch.load(folder/variant/'model.pt',map_location='cpu',weights_only=True)
                y=np.sqrt(f.validation_mse)*ck0['std'][-1]
            axes[row,0].plot(f.epoch,y,label=f'Candidate {candidate}')
        for seed in SEEDS:
            folder=OUT/('full' if stage=='history' else stage)/f'seed_{seed}'
            if variant is None:
                f=pd.read_csv(folder/'training.csv');y=f.optimization_rmse
            else:
                f=pd.read_csv(folder/variant/'training_progress.csv');y=f.train_rmse
            axes[row,1].plot(f.epoch,y,label=str(seed))
        axes[row,0].set_title(stage+' — inner validation')
        axes[row,1].set_title(stage+' — final training')
        for ax in axes[row]:
            ax.set(xlabel='Epoch',ylabel='RMSE');ax.grid(alpha=.2);ax.legend(fontsize=8,ncol=2)
    fig.tight_layout();fig.savefig(figdir/'training_curves.png',dpi=200,bbox_inches='tight');plt.close(fig)
    low=np.floor(min(min(f.truth.min(),f.prediction.min()) for f in frames.values())/10)*10
    high=np.ceil(max(max(f.truth.max(),f.prediction.max()) for f in frames.values())/10)*10
    x=np.arange(1,len(ids)+1)
    fig,axes=plt.subplots(8,1,figsize=(7.2,15.5),sharex=True,sharey=True)
    for i,(ax,method) in enumerate(zip(axes,ORDER)):
        f=frames[method]
        ax.plot(x,f.truth,color='blue',lw=.65,label='Ground truth')
        ax.plot(x,f.prediction,color='#ec342b',lw=.65,label=method)
        ax.set(title=f'({chr(97+i)})',ylabel='NOX',xlim=(1,len(ids)),ylim=(low,high))
        ax.legend(loc='upper left',ncol=2,fontsize=9);ax.grid(alpha=.2)
    axes[-1].set_xlabel('Test samples');fig.tight_layout(h_pad=.7)
    for ext in ['png','pdf','svg']:fig.savefig(figdir/f'gt_prediction_comparison.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)
    # Actual internal states of the selected, refitted seed42 model.
    ck=torch.load(manifest['full/42']['checkpoint'],map_location='cpu',weights_only=True)
    model=MultiScaleSegmentTransformer(**ck['model_config']);model.load_state_dict(ck['state_dict']);model.eval()
    raw,cut,_=b.load();a=raw[ck['features']].to_numpy(dtype=np.float64)
    a=((a-np.array(ck['mean'][:-1]))/np.array(ck['std'][:-1])).astype('float32')
    windows=torch.from_numpy(np.stack([a[t-47:t+1] for t in ids]))
    state={k:[] for k in ['prediction','scale_weights','scale_lengths','history_correction','anchor_prediction']}
    with torch.no_grad():
        for batch in windows.split(128):
            output=model(batch,adaptive=ck['adaptive'])
            for k in state:state[k].append(output[k].numpy())
    state={k:np.concatenate(v) for k,v in state.items()}
    pred=state['prediction']*ck['std'][-1]+ck['mean'][-1]
    error=float(np.max(abs(pred-frames['MSCL-SS'].prediction.to_numpy())))
    assert error<2e-4
    scales=np.array(ck['model_config']['scales']);lengths=state['scale_lengths'];weights=state['scale_weights']
    assert np.allclose(weights.sum(1),1,atol=1e-6)
    assert np.allclose(lengths.sum(2),scales[None],atol=1e-4)
    b.save(OUT/'intermediate_state_audit.json',dict(seed=42,prediction_reproduction_error=error,scales=scales.tolist(),weight_mean=weights.mean(0).tolist(),weight_std=weights.std(0).tolist(),length_mean=lengths.mean(0).tolist(),length_std=lengths.std(0).tolist(),note='Learned computational states, not identified physical stages or causal effects.'))
    pd.DataFrame(dict(row_index=ids,**{f'weight_{s}':weights[:,j] for j,s in enumerate(scales)},**{f'length_{s}_segment_{k+1}':lengths[:,j,k] for j,s in enumerate(scales) for k in range(lengths.shape[-1])})).to_csv(OUT/'intermediate_states_seed42.csv',index=False)
    fig,axes=plt.subplots(2,1,figsize=(7.2,4.8),sharex=True);colors=['#2b78ad','#ee8d32','#579d55']
    for j,s in enumerate(scales):axes[0].plot(x,weights[:,j],color=colors[j],lw=.8,label=f'Scale {s}')
    axes[0].set(ylabel='Fusion weight',title='(a) Scale weights',ylim=(0,1));axes[0].legend(ncol=3,fontsize=9)
    end=np.cumsum(lengths[:,-1],1)-scales[-1];start=np.full(len(ids),-scales[-1])
    for k in range(lengths.shape[-1]):
        axes[1].fill_between(x,start,end[:,k],color=colors[k],alpha=.6,label=f'Segment {k+1}')
        if k<lengths.shape[-1]-1:axes[1].plot(x,end[:,k],lw=.65,color='#333333')
        start=end[:,k]
    for boundary in [-32,-16]:axes[1].axhline(boundary,color='black',ls='--',lw=.65)
    axes[1].set(ylabel='Offset from window end',xlabel='Test samples',title='(b) Learned segmentation of the longest window',ylim=(-48,0));axes[1].legend(ncol=3,fontsize=8)
    for ax in axes:ax.set_xlim(1,len(ids));ax.grid(alpha=.15)
    fig.tight_layout()
    for ext in ['png','pdf','svg']:fig.savefig(figdir/f'gt_intermediate_states.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)
    b.save(OUT/'verification.json',audit)
    note=('8种方法，随机种子42—46；GT2011全部7411条记录按时间70:30划分，最终有效训练/测试窗口5140/2177。'
          '参数及训练轮次仅按外层训练区间内的时间验证选择；随后在全部训练区间重训。MSCL-SS保留完整结构与全部辅助目标。'
          'SVR、Transformer、TCN、GRU、ExtraTrees复用已核验的同协议五种子结果；本轮补跑LSTM、当前分支和完整模型。'
          'MSCL-SS分两个阶段各搜索4组配置，总计算预算不等于单阶段基线。该测试区间曾用于此前探索，不能视为全新盲测。'
          '误差以原始NOX单位计算。标准差反映固定划分下的随机性，SVR的零标准差来自确定性拟合。')
    page='<html><meta charset="utf-8"><title>GT2011 final comparison</title><style>body{font:16px Arial;max-width:1100px;margin:32px auto;line-height:1.6}table{border-collapse:collapse}td,th{border:1px solid #ddd;padding:8px}img{max-width:100%}</style><h1>GT2011：8种方法最终对比</h1><p>'+note+'</p>'
    page+=d.to_html(index=False)+'<h2>逐种子结果</h2>'+table.sort_values(['method','seed']).to_html(index=False,float_format=lambda v:f'{v:.4f}')
    page+='<h2>其他已评估方法及旧版结果</h2><p>以下保留为补充比较，未纳入本轮指定的8方法主表；旧版MSCL-SS和当前分支未使用本轮参数选择。</p>'+display(extra).to_html(index=False)
    page+='<h2>参数选择</h2>'+pd.DataFrame(params).to_html(index=False)+'<h2>与完整模型的成对比较</h2>'+pd.DataFrame(pairs).to_html(index=False)
    for stem in ['rmse','training_curves','gt_prediction_comparison','gt_intermediate_states']:page+=f'<h2>{stem}</h2><img src="figures/{stem}.png">'
    page+='<p>训练曲线：current/history为每轮结束后模型的训练集RMSE；LSTM为训练时累计批次误差，二者仅用于各自收敛诊断。验证曲线均在对应轮次结束后计算。</p>'
    page+='<p>预测图固定使用seed42、全部2177个测试终点及统一坐标范围。中间状态图来自同一模型，已验证与保存预测一致；权重与边界不等价于物理贡献或真实工艺阶段。</p></html>'
    (OUT/'report.html').write_text(page,encoding='utf-8')
    (OUT/'REPORT.md').write_text('# GT2011 最终比较\n\n'+note+'\n\n'+d.to_csv(index=False),encoding='utf-8')
    print(d.to_string(index=False))

if __name__=='__main__':main()
