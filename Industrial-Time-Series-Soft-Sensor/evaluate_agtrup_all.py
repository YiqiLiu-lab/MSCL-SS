"""Cache external inference after all seven external checkpoints are frozen."""
import argparse,json
import numpy as np
import pandas as pd
import torch
import run_agtrup_all_comparison as b

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--external-only',action='store_true');a=ap.parse_args();torch.set_num_threads(2)
    proto=json.loads((b.ROOT/'protocol.json').read_text());frozen=json.loads((b.ROOT/'frozen_checkpoints.json').read_text())
    assert b.sha(b.OLD/'subset.csv')==proto['source_sha256'] and b.sha(b.HOME/'run_agtrup_all_comparison.py')==proto['runner_sha256']
    assert b.sha(b.HOME/'run_agtrup_timemixer_pdm.py')==proto['adapter_sha256']
    for name in b.NAMES:assert b.sha(b.ROOT/name/'model.pt')==frozen[name]['sha256']
    raw,x,y,ids,mean,std=b.data();truth=raw.T1_PO4.iloc[ids[1]].to_numpy();rows=[]
    for name in b.NAMES:
        pfile=b.ROOT/f'{name}_test_predictions.csv';proof=b.ROOT/name/'inference.json'
        if pfile.exists() and proof.exists():
            info=json.loads(proof.read_text());assert info['checkpoint_sha256']==frozen[name]['sha256'] and b.sha(pfile)==info['prediction_sha256']
        else:
            net=b.build_model(name,b.config(name));net.load_state_dict(torch.load(b.ROOT/name/'model.pt',weights_only=True,map_location='cpu'));net.eval()
            with torch.no_grad():p=torch.cat([b.forward(net,xb,'test') for xb,_ in b.batches(x,y,ids[1])]).numpy()*std[-1]+mean[-1]
            pd.DataFrame(dict(row_index=ids[1],date=raw.date.iloc[ids[1]].to_numpy(),truth=truth,prediction=p)).to_csv(pfile,index=False)
            b.dump(proof,dict(checkpoint_sha256=frozen[name]['sha256'],prediction_sha256=b.sha(pfile)))
        f=pd.read_csv(pfile);assert np.array_equal(f.row_index,ids[1]) and np.allclose(f.truth,truth,atol=1e-5)
        rows.append(dict(model='InduTS_'+name,parameters=frozen[name]['parameters'],**b.score(f.truth.to_numpy(),f.prediction.to_numpy())))
        print('INFERENCE_COMPLETE',name,flush=True)
    pd.DataFrame(rows).to_csv(b.ROOT/'external_metrics.csv',index=False)
    if a.external_only:return
    assert (b.OLD/'verification.json').exists()
    for name in ['full','supervised','transformer','ridge']:
        f=pd.read_csv(b.OLD/f'{name}_test_predictions.csv');assert np.array_equal(f.row_index,ids[1]) and np.allclose(f.truth,truth,atol=1e-5)
        rows.append(dict(model='existing_'+name,**b.score(f.truth.to_numpy(),f.prediction.to_numpy())))
    table=pd.DataFrame(rows).sort_values('RMSE');table.to_csv(b.ROOT/'metrics.csv',index=False);print(table.to_string(index=False))
    b.dump(b.ROOT/'evaluation_protocol.json',dict(external_group='All seven external models frozen before external testing.',original_group='Original full/supervised/Transformer frozen together before their testing.',parameter_changes_after_external_testing=False,test_rows=len(ids[1])))

if __name__=='__main__':main()
