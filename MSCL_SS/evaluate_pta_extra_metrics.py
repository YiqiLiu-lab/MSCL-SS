"""PTA supplemental diagnostics using archived per-seed predictions."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent/'results'
OUT=ROOT/'pta_additional_metrics_20261109';OUT.mkdir(exist_ok=True)
METHODS={'ridge':'Ridge','svr':'SVR','lstm':'LSTM','Transformer':'Transformer','TCN':'TCN',
         'MSACNN':'MSACNN','DLinear':'DLinear','PatchTST':'PatchTST','current_only':'Current-state baseline','full':'MSCL-SS (lr=0.002)'}
def main():
    rows=[];audit={};reference=None
    for key,label in list(METHODS.items())+[('original_full','MSCL-SS (original)')]:
        for seed in range(42,47):
            run='pta_reviewed_five_seed_20261012'+('' if seed==42 else f'_s{seed}')
            if key=='Transformer':run='pta_library_transformer_five_seed_20261012'
            if key=='full':run=f'pta_lr0002_s{seed}_20261012'
            name='full' if key=='original_full' else key
            path=ROOT/run/f'seed_{seed}'/name/'predictions.csv';f=pd.read_csv(path)
            assert len(f)==63
            if reference is None:reference=f
            np.testing.assert_array_equal(f.row_index,reference.row_index)
            np.testing.assert_allclose(f.truth,reference.truth,atol=1e-6,rtol=0)
            y=f.truth.to_numpy();p=f.prediction.to_numpy();e=p-y
            assert np.isfinite(e).all()
            rows.append(dict(method=label,seed=seed,RMSE=np.sqrt(np.mean(e**2)),MAE=np.mean(abs(e)),
                R2=1-np.sum(e**2)/np.sum((y-y.mean())**2),CC=np.corrcoef(y,p)[0,1],
                P95_AE=np.quantile(abs(e),.95),Bias=np.mean(e)))
            audit[f'{label}/{seed}']=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    df=pd.DataFrame(rows);df.to_csv(OUT/'metrics.csv',index=False)
    order=list(METHODS.values())+['MSCL-SS (original)']
    stats=df.groupby('method')[['RMSE','MAE','R2','CC','P95_AE','Bias']].agg(['mean','std']).reindex(order)
    stats.columns=['_'.join(c) for c in stats.columns];stats.to_csv(OUT/'summary.csv')
    note='PTA:63 common test endpoints; seeds42--46; metrics computed per seed then mean/sample SD. Complete model uses selected historical learning rate0.002; original full model retained separately for audit. P95-AE uses linear empirical quantile. Bias=prediction minus truth. Ridge/SVR deterministic. Only63 temporally dependent test endpoints: tail metrics are exploratory. This does not resolve previously identified repeated records across partitions.'
    (OUT/'report.html').write_text('<meta charset="utf-8"><style>body{font:15px Arial;margin:30px}td,th{padding:7px}</style><h1>PTA additional metrics</h1><p>'+note+'</p>'+stats.to_html(float_format=lambda x:f'{x:.6f}')+'<h2>Per-seed metrics</h2>'+df.to_html(index=False,float_format=lambda x:f'{x:.6f}'),encoding='utf8')
    (OUT/'audit.json').write_text(json.dumps(dict(sources=audit,n_test=63,notes=note),indent=2),encoding='utf8')
    lines=[r'\begin{table}[t]',r'\caption{Additional PTA metrics over five seeds (mean $\pm$ standard deviation).}',r'\label{tab:pta_extra}',r'\centering\scriptsize',r'\setlength{\tabcolsep}{3pt}',r'\begin{tabular}{lccc}\toprule',r'Method & CC & P95-AE & Bias \\ \midrule']
    for name in order[:-1]:
        r=stats.loc[name];lines.append(name.replace(' (lr=0.002)','')+' & '+' & '.join(f'${r[k+"_mean"]:.4f} \\pm {r[k+"_std"]:.4f}$' for k in ['CC','P95_AE','Bias'])+r' \\')
    lines += [r'\bottomrule\end{tabular}',r'\end{table}']
    (OUT/'table.tex').write_text('\n'.join(lines),encoding='utf8')
    print(stats.to_string())
if __name__=='__main__':main()
