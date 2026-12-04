"""Inspect actual joint-model branch outputs, without retraining or smoothing."""
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import run_water_matched_joint_ablation as src

def main():
    torch.set_num_threads(1)
    root=src.ROOT/'MSCL_SS/results/water_comparison_five_seeds_20261029'
    out=root/'branch_diagnostics_seed46';out.mkdir(exist_ok=True)
    record=src.v2.read(src.ROOT/'MSCL_SS/results/water_joint_five_seeds_20261027/seed_46/full/joint/done.json')
    assert src.v2.sha(record['checkpoint'])==record['sha256']
    net,ck=src.v2.load(record['checkpoint']);ds,info=src.v2.prior.datasets('final')
    chunks=[];mean=float(info['mean'][-1]);std=float(info['std'][-1])
    with torch.no_grad():
        for x,y,ids in DataLoader(ds[2],batch_size=64,shuffle=False):
            r=net(x,adaptive=ck['adaptive'])
            chunks.append(pd.DataFrame(dict(row_index=ids.numpy(),truth=y.numpy()*std+mean,
                current=r['anchor_prediction'].numpy()*std+mean,
                final=r['prediction'].numpy()*std+mean,
                correction=r['history_correction'].numpy()*std)))
    frame=pd.concat(chunks,ignore_index=True);frame.insert(0,'sample',np.arange(1,len(frame)+1))
    ref=pd.read_csv(root/'MSCL-SS/seed_46/predictions.csv')
    np.testing.assert_array_equal(frame.row_index,ref.row_index)
    np.testing.assert_allclose(frame.final,ref.prediction,atol=2e-6,rtol=0)
    np.testing.assert_allclose(frame.final,frame.current+frame.correction,atol=2e-6,rtol=0)
    bound=float(net.history_correction_limit)*std
    frame['required_correction']=frame.truth-frame.current
    frame['bound_utilization']=frame.correction.abs()/bound
    frame.to_csv(out/'branch_predictions.csv',index=False)
    rows=[]
    for name,part in [('all',frame),('peak_interval',frame.query('7000 <= sample <= 8500'))]:
        rows.append(dict(interval=name,n=len(part),current_rmse=float(np.sqrt(np.mean((part.current-part.truth)**2))),
            final_rmse=float(np.sqrt(np.mean((part.final-part.truth)**2))),
            saturation95_fraction=float((part.bound_utilization>=.95).mean()),
            required_beyond_bound_fraction=float((part.required_correction.abs()>bound).mean()),
            max_utilization=float(part.bound_utilization.max())))
    peak=frame.loc[frame.truth.idxmax()]
    report=dict(checkpoint=record,seed=46,bound_original_units=bound,
        bound_standardized=float(net.history_correction_limit),statistics=rows,
        largest_true_peak=peak.to_dict(),note='Current branch is the jointly fine-tuned branch inside the final model, not the separate current-only baseline. Desired correction uses observed test labels for post-hoc diagnosis only. No retraining.')
    (out/'diagnostics.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    plt.rcParams.update({'font.family':'Times New Roman','font.size':9,'pdf.fonttype':42,'path.simplify':False})
    part=frame.query('7000 <= sample <= 8500')
    fig,axes=plt.subplots(3,1,figsize=(7,6),sharex=True)
    axes[0].plot(part['sample'],part.truth,color='blue',lw=.8,label='Ground truth')
    axes[0].plot(part['sample'],part.current,color='#8b8b8b',lw=.7,label='Current branch')
    axes[0].plot(part['sample'],part.final,color='#e6332a',lw=.8,label='MSCL-SS')
    axes[0].set_ylabel('Phosphate (mg/L)');axes[0].set_title('(a) Current and final predictions',fontsize=10)
    axes[1].plot(part['sample'],part.required_correction,color='#777777',lw=.65,label='Observed target minus current prediction')
    axes[1].plot(part['sample'],part.correction,color='#009e73',lw=.85,label='Learned history contribution')
    axes[1].axhline(bound,color='#bb3333',ls='--',lw=.8,label='Residual bounds')
    axes[1].axhline(-bound,color='#bb3333',ls='--',lw=.8)
    axes[1].axhline(0,color='black',lw=.4);axes[1].set_ylabel('Contribution (mg/L)')
    axes[1].set_title('(b) History contribution and required adjustment',fontsize=10)
    axes[2].plot(part['sample'],part.current-part.truth,color='#888888',lw=.7,label='Current-branch error')
    axes[2].plot(part['sample'],part.final-part.truth,color='#e6332a',lw=.7,label='Final error')
    axes[2].axhline(0,color='black',lw=.5);axes[2].set_ylabel('Error (mg/L)');axes[2].set_xlabel('Test sample')
    axes[2].set_title('(c) Signed prediction errors',fontsize=10)
    for ax in axes:
        ax.grid(color='#dddddd',lw=.5);ax.legend(loc='upper left',fontsize=7,framealpha=.95,ncol=2)
        ax.set_xlim(7000,8500)
    fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(out/f'branch_diagnosis.{ext}',dpi=300)
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
