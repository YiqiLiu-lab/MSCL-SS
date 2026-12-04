"""Post-hoc additional metrics on all saved five-seed predictions."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent.parent
BASE=ROOT/'MSCL_SS/results/water_comparison_five_seeds_20261029'
OUT=BASE/'additional_metrics';OUT.mkdir(exist_ok=True)
METHODS=['SVR','LSTM','Transformer','TCN','GRU','ExtraTrees','MSCL-SS']
DATA=ROOT/'outputs/segment_contrast/runs/agtrup_anchor_tuning_v1/final/subset.csv'

def main():
    raw=pd.read_csv(DATA);train=raw.T1_PO4.iloc[95:31248].to_numpy()
    threshold=float(np.quantile(train,.9));ids=np.arange(31343,44640)
    truth=raw.T1_PO4.iloc[ids].to_numpy();high=truth>=threshold
    rows=[];sources={}
    for method in METHODS:
        for seed in range(42,47):
            path=BASE/method/f'seed_{seed}/predictions.csv';f=pd.read_csv(path)
            np.testing.assert_array_equal(f.row_index,ids)
            np.testing.assert_allclose(f.truth,truth,atol=2e-6,rtol=0)
            pred=f.prediction.to_numpy();assert np.isfinite(pred).all()
            error=pred-truth
            rows.append(dict(method=method,seed=seed,CC=float(np.corrcoef(truth,pred)[0,1]),
                P95_AE=float(np.quantile(abs(error),.95)),Bias=float(error.mean()),
                High_RMSE=float(np.sqrt(np.mean(error[high]**2))),
                High_Bias=float(error[high].mean()),high_count=int(high.sum())))
            sources[f'{method}/{seed}']=hashlib.sha256(path.read_bytes()).hexdigest()
    df=pd.DataFrame(rows);df.to_csv(OUT/'metrics.csv',index=False)
    summary=df.groupby('method')[['CC','P95_AE','Bias','High_RMSE','High_Bias']].agg(['mean','std']).reindex(METHODS)
    summary.columns=['_'.join(c) for c in summary.columns];summary.to_csv(OUT/'summary.csv')
    original=pd.read_csv(BASE/'summary.csv').set_index('method')
    original.join(summary).to_csv(OUT/'all_metrics_summary.csv')
    note=(f'Five matched seeds42--46; same{len(ids)} test endpoints. High concentration: measured T1_PO4 >= training-target90th percentile '
          f'{threshold:g} mg/L; {high.sum()} test points ({100*high.mean():.2f}%). Threshold estimated only from31153 training window endpoints. '
          'CC: Pearson correlation per seed. P95-AE:95th percentile of absolute errors per seed. Bias: mean(prediction-truth), negative means underestimation. '
          'High-RMSE and High-Bias use the same high-concentration mask for every model. Means and sample SD summarize per-seed metrics, not averaged predictions. '
          'SVR deterministic. Additional metrics are post-hoc diagnostics; no retraining or selection of models. CC is not R2; signed Bias can cancel across observations and seeds.')
    (OUT/'report.html').write_text('<meta charset="utf-8"><style>body{font:16px Arial;max-width:1400px;margin:30px auto}td,th{padding:8px}</style><h1>Wastewater additional metrics</h1><p>'+note+'</p>'+summary.to_html(float_format=lambda x:f'{x:.6f}')+'<h2>Per-seed metrics</h2>'+df.to_html(index=False,float_format=lambda x:f'{x:.6f}'),encoding='utf8')
    (OUT/'audit.json').write_text(json.dumps(dict(threshold=threshold,training_target_rows=[95,31248],test_count=len(ids),high_count=int(high.sum()),
        data_sha256=hashlib.sha256(DATA.read_bytes()).hexdigest(),prediction_hashes=sources,definitions=note),indent=2),encoding='utf8')
    lines=[r'\begin{table}[t]',r'\caption{Additional wastewater metrics over five seeds (mean $\pm$ standard deviation). High-RMSE uses measured concentrations $\geq 1.5$ mg/L (371 test samples).}',
        r'\label{tab:water_extra_metrics}',r'\centering\scriptsize',r'\setlength{\tabcolsep}{2pt}',r'\begin{tabular}{lcccc}\toprule',r'Method & CC & P95-AE & Bias & High-RMSE \\ \midrule']
    for m in METHODS:
        row=summary.loc[m];lines.append(m+' & '+' & '.join(f'${row[k+"_mean"]:.3f} \\pm {row[k+"_std"]:.3f}$' for k in ['CC','P95_AE','Bias','High_RMSE'])+r' \\')
    lines += [r'\bottomrule\end{tabular}',r'\end{table}']
    (OUT/'table.tex').write_text('\n'.join(lines),encoding='utf8')
    print(note);print(summary.to_string())

if __name__=='__main__':main()
