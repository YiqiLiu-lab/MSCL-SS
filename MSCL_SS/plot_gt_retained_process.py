"""Visualize the retained 12/24/48, LR=1e-4 GT model, fixed seed 42."""
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import gt_final_suite as s

def main():
    torch.set_num_threads(1)
    source=s.b.HOME/'results/gt_history_lr_20261014'
    out=source/'process_visualization';out.mkdir(exist_ok=True)
    rec=s.b.read(source/'full/seed_42/done.json')
    assert s.b.sha(rec['checkpoint'])==rec['sha256']
    ck=torch.load(rec['checkpoint'],map_location='cpu',weights_only=True)
    net=s.MultiScaleSegmentTransformer(**ck['model_config']);net.load_state_dict(ck['state_dict']);net.eval()
    raw,cut,_=s.b.load();scales=np.array(ck['model_config']['scales']);assert list(scales)==[12,24,48]
    ids=np.arange(cut+47,len(raw));a=raw[ck['features']].to_numpy(dtype=np.float64)
    a=((a-np.array(ck['mean'][:-1]))/np.array(ck['std'][:-1])).astype('float32')
    windows=torch.from_numpy(np.stack([a[t-47:t+1] for t in ids]))
    state={k:[] for k in ['prediction','scale_weights','scale_lengths','history_correction','anchor_prediction']}
    with torch.no_grad():
        for batch in windows.split(128):
            r=net(batch,adaptive=ck['adaptive'])
            for k in state:state[k].append(r[k].numpy())
    state={k:np.concatenate(v) for k,v in state.items()}
    pred=state['prediction']*ck['std'][-1]+ck['mean'][-1]
    anchor=state['anchor_prediction']*ck['std'][-1]+ck['mean'][-1]
    delta=state['history_correction']*ck['std'][-1]
    truth=raw.NOX.iloc[ids].to_numpy();weights=state['scale_weights'];lengths=state['scale_lengths']
    saved=pd.read_csv(source/'full/seed_42/predictions.csv')
    assert np.array_equal(ids,saved.row_index)
    assert np.max(abs(pred-saved.prediction))<2e-4
    assert np.allclose(weights.sum(1),1,atol=1e-6)
    assert np.allclose(lengths.sum(2),scales[None],atol=1e-4)
    assert np.max(abs(pred-anchor-delta))<2e-5
    x=np.arange(1,len(ids)+1);colors=['#276ba5','#e18a2b','#409277']
    plt.rcParams.update({'font.family':'Times New Roman','font.size':11,'svg.fonttype':'none'})
    def save(fig,name):
        fig.tight_layout()
        for ext in ['png','pdf','svg']:fig.savefig(out/f'{name}.{ext}',dpi=300,bbox_inches='tight')
        plt.close(fig)
    fig,ax=plt.subplots(2,1,figsize=(7.2,5),sharex=True)
    for j,l in enumerate(scales):ax[0].plot(x,weights[:,j],lw=.8,color=colors[j],label=f'Window {l}')
    ax[0].set(title='(a) Adaptive scale fusion',ylabel='Fusion weight');ax[0].legend(ncol=3)
    boundaries=np.cumsum(lengths[:,-1],axis=1)-48;start=np.full(len(x),-48.)
    for k in range(3):
        ax[1].fill_between(x,start,boundaries[:,k],color=colors[k],alpha=.65,label=f'Segment {k+1}')
        if k<2:ax[1].plot(x,boundaries[:,k],color='#333333',lw=.7)
        start=boundaries[:,k]
    for v in [-32,-16]:ax[1].axhline(v,color='black',ls='--',lw=.8)
    ax[1].set(title='(b) Learned boundaries in the 48-step window',ylabel='Relative window coordinate',xlabel='Test sample',ylim=(-48,0));ax[1].legend(ncol=3,fontsize=9)
    for p in ax:p.set_xlim(1,len(x));p.grid(alpha=.15)
    save(fig,'gt_scale_segmentation')
    fig,ax=plt.subplots(3,1,figsize=(7.2,6.8),sharex=True)
    ax[0].plot(x,truth,color='blue',lw=.7,label='Measured');ax[0].plot(x,pred,color='#d84635',lw=.7,label='MSCL-SS');ax[0].set(title='(a) Quality estimation',ylabel='NOX');ax[0].legend(ncol=2)
    ax[1].plot(x,truth-anchor,color='#707070',lw=.7,label='Measured minus current-state prediction')
    ax[1].plot(x,delta,color='#d84635',lw=.9,label='Historical contribution')
    ax[1].set(title='(b) Prediction gap and historical contribution',ylabel='NOX difference');ax[1].legend(fontsize=8)
    gain=np.abs(truth-anchor)-np.abs(truth-pred)
    ax[2].plot(x,gain,color='#276ba5',lw=.65);ax[2].axhline(0,color='black',lw=.7)
    ax[2].set(title='(c) Change in absolute prediction error',ylabel='Error reduction',xlabel='Test sample')
    for p in ax:p.set_xlim(1,len(x));p.grid(alpha=.2)
    save(fig,'gt_history_effect')
    frame=pd.DataFrame(dict(row_index=ids,truth=truth,prediction=pred,current_prediction=anchor,history_contribution=delta,absolute_error_reduction=gain,
        **{f'weight_{l}':weights[:,j] for j,l in enumerate(scales)},
        **{f'length_{l}_{k+1}':lengths[:,j,k] for j,l in enumerate(scales) for k in range(3)}))
    frame.to_csv(out/'states_seed42.csv',index=False)
    audit=dict(checkpoint=rec,seed=42,test_samples=len(ids),scales=scales.tolist(),weight_mean=weights.mean(0).tolist(),weight_std=weights.std(0).tolist(),
        length_mean=lengths.mean(0).tolist(),length_std=lengths.std(0).tolist(),current_metrics=s.b.calc(truth,anchor),full_metrics=s.b.calc(truth,pred),
        improved_point_fraction=float((gain>0).mean()),delta_range=[float(delta.min()),float(delta.max())],prediction_reproduction_error=float(np.max(abs(pred-saved.prediction))))
    s.b.save(out/'audit.json',audit)
    (out/'report.html').write_text('<meta charset="utf-8"><style>body{font:16px Arial;max-width:1000px;margin:30px auto}img{max-width:100%}</style><h1>GT2011 原窗口模型：过程可视化</h1><p>12/24/48，学习率0.0001，固定种子42，全部2177个测试终点。直接提取已保存模型，无重训、无平滑、无挑选展示区间。权重和边界属于模型内部状态，不等价于物理重要性或真实工艺阶段。</p><img src="gt_scale_segmentation.png"><p>虚线表示等长分段参考位置；上图显示不同样本的尺度加权，下图显示最长窗口内的分段边界。</p><img src="gt_history_effect.png"><p>最后一行正值表示历史分支降低了该样本的绝对误差，负值表示恶化。真实质量仅用于事后分析，没有输入预测模型。这是单种子示例，稳定性需要结合五种子结果。</p>',encoding='utf-8')
    print(audit)

if __name__=='__main__':main()
