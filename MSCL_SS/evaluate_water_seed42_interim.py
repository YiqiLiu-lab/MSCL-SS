"""Read-only checkpoint evaluation requested while other seeds continue training."""
import datetime
import numpy as np
import pandas as pd
import torch
import run_water_mechanism_suite as s

def main():
    torch.set_num_threads(1)
    out=s.OUT/'interim_seed42';out.mkdir(exist_ok=True)
    groups=['current_only',*s.GROUPS,'no_joint']
    records={g:s.checkpoint(42,g) for g in groups}
    for r in records.values():assert s.sha(r['checkpoint'])==r['sha256']
    s.save(out/'audit.json',dict(seed=42,checkpoints=records,
        requested_early_evaluation=True,other_seeds_unchanged=True,
        note='All seed42 checkpoints frozen before evaluation. Other seeds still running. No test-based parameter changes.',
        evaluated_at=datetime.datetime.now().isoformat()))
    rows=[];reference=None
    for group in groups:
        ck=torch.load(records[group]['checkpoint'],map_location='cpu',weights_only=True)
        cls=s.SequenceBaseline if group=='current_only' else s.MultiScaleSegmentTransformer
        net=cls(**ck['model_config']);net.load_state_dict(ck['state_dict'])
        ds,info,_,_=s.data(42,ck['model_config']['window'])
        y,p,_,ids=s.evaluate(net,ds[2],torch.device('cpu'),ck['adaptive'])
        np.testing.assert_array_equal(ids,np.arange(31343,44640))
        y=y*info['std'][-1]+info['mean'][-1];p=p*info['std'][-1]+info['mean'][-1]
        if reference is None:reference=y
        np.testing.assert_array_equal(reference,y)
        pd.DataFrame(dict(row_index=ids,truth=y,prediction=p)).to_csv(out/f'{group}_predictions.csv',index=False)
        row=dict(group=group,method=s.LABELS[group],seed=42,**s.metrics(y,p));rows.append(row)
        pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
        print(row,flush=True)
    df=pd.DataFrame(rows);base=df.loc[df.group=='full','RMSE'].iloc[0]
    df['RMSE_minus_full']=df.RMSE-base;df.to_csv(out/'metrics.csv',index=False)
    html='<meta charset="utf-8"><style>body{font:16px Arial;max-width:1100px;margin:30px auto}td,th{padding:8px}</style><h1>Wastewater ablations: seed42 interim evaluation</h1><p>13,297 common test endpoints. Other seeds continue unchanged. Single-seed results, not five-seed statistics. No-joint is the40-epoch historical checkpoint; the other historical variants also receive20 joint epochs.</p>'
    html+=df.to_html(index=False,float_format=lambda x:f'{x:.6f}')
    (out/'report.html').write_text(html,encoding='utf8')
    assert all(s.sha(r['checkpoint'])==r['sha256'] for r in records.values())
    s.save(out/'complete.json',dict(rows=len(rows),seed=42,checkpoints_unchanged=True,same_test_endpoints=True))

if __name__=='__main__':main()
