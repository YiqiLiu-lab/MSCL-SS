"""External architectures under the existing Agtrup 70/30 protocol."""
from pathlib import Path
import argparse, json, hashlib, random, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import torch
from models.registry import get_model_package

HOME = Path(__file__).resolve().parent
OLD = HOME.parent/'outputs/segment_contrast/runs/agtrup_7030_all_s42_e40_v1'
ROOT = HOME/'results/agtrup_all_7030_s42_e40_v1'
NAMES = ['Transformer','PatchTST','TimeMixer','MSACNN','LSTM','TCN','iTransformer']
WINDOW = max(json.loads((OLD/'window_evidence.json').read_text())['scales']['routing_flow'])
from run_agtrup_timemixer_pdm import TimeMixerPDM

def build_model(name, cfg):
    return TimeMixerPDM(cfg) if name=='TimeMixer' else get_model_package(name).Model(cfg)

def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def config(name):
    package = get_model_package(name)
    cfg = package.MODEL_CONFIG()
    settings = dict(model=name,task='soft_sensor',enc_in=8,dec_in=8,C_in=8,C_out=1,
        seq_len=WINDOW,label_len=0,pred_len=1,d_model=64,d_ff=128,e_layers=2,n_heads=4,
        dropout=.05,hidden_dim=64,batch_size=64,epoch=40,learning_rate=.0003,
        weight_decay=.0005,device='cpu',use_cuda=False,embed='timeF',freq='t',seed=42,
        patch_len=12,stride=6 if name=='PatchTST' else 1,
        down_sampling_window=2,down_sampling_layers=2,down_sampling_method='avg',
        decomp_method='moving_avg',moving_avg=25)
    for k,v in settings.items():
        if hasattr(cfg,k):setattr(cfg,k,v)
    cfg.validate()
    return cfg

def data():
    audit=json.loads((OLD/'data_audit.json').read_text())
    raw=pd.read_csv(OLD/'subset.csv')
    mean=np.array(audit['mean'],dtype=np.float32);std=np.array(audit['std'],dtype=np.float32)
    values=raw[audit['features']+[audit['target']]].to_numpy(dtype=np.float32)
    z=(values-mean)/std
    ids=[np.array(audit['target_row_indices'][i]) for i in (0,2)]
    cut=audit['split_raw_rows'][0]
    assert np.allclose(values[:cut].mean(0),mean) and np.allclose(values[:cut].std(0),std)
    assert ids[0].max()<cut and ids[1].min()-(WINDOW-1)>=cut
    return raw,torch.tensor(z[:,:8]),torch.tensor(z[:,8]),ids,mean,std

def forward(net,x,flag='train'):
    # No target values, calendar features or teacher forcing enter any model.
    out=net(x_enc=x,x_mark_enc=None,x_dec=None,x_mark_dec=None,batch_y=None,flag=flag)
    # TimeMixer returns per-time estimates; our task supervises the window endpoint.
    if isinstance(out,torch.Tensor) and out.ndim==3 and out.shape[1]==WINDOW:
        out=out[:,-1,:]
    assert isinstance(out,torch.Tensor) and out.numel()==len(x),str(getattr(out,'shape',None))
    return out.reshape(-1)

def batches(x,y,ids):
    for start in range(0,len(ids),64):
        ix=torch.as_tensor(ids[start:start+64],dtype=torch.long)
        yield x[ix[:,None]+torch.arange(1-WINDOW,1)[None,:]].clone(),y[ix]

def score(y,p):
    return dict(RMSE=float(np.sqrt(np.mean((y-p)**2))),MAE=float(np.mean(abs(y-p))),
        R2=float(1-np.sum((y-p)**2)/np.sum((y-y.mean())**2)))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--one',choices=NAMES);ap.add_argument('--smoke',action='store_true');ap.add_argument('--train-only',action='store_true');ap.add_argument('--evaluate-only',action='store_true');a=ap.parse_args()
    torch.set_num_threads(2);ROOT.mkdir(parents=True,exist_ok=True)
    if a.one:
        random.seed(42);np.random.seed(42);torch.manual_seed(42)
        cfg=config(a.one);net=build_model(a.one,cfg)
        raw,x,y,ids,mean,std=data()
        dest=ROOT/a.one;dest.mkdir(exist_ok=True)
        if not a.smoke and (dest/'done.json').exists():return
        optim=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.0005)
        if a.smoke:
            xb,yb=next(batches(x,y,ids[0][:8]));net.train()
            pred=forward(net,xb);loss=((pred-yb)**2).mean();loss.backward()
            assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
            if a.one=='TimeMixer':
                assert all(any(p.grad is not None and p.grad.abs().sum()>0 for p in block.parameters()) for block in net.pdm_blocks)
            optim.step();net.eval()
            with torch.no_grad():assert torch.isfinite(forward(net,xb,'test')).all()
            dump(dest/'smoke.json',dict(passed=True,output_shape=list(pred.shape),loss=float(loss.detach())))
            print('SMOKE PASS',a.one,flush=True);return
        dump(dest/'config.json',cfg.to_dict());rng=np.random.default_rng(42);log=[];t=time.time()
        for epoch in range(40):
            net.train();total=0.;count=0
            for xb,yb in batches(x,y,rng.choice(ids[0],8192,replace=False)):
                optim.zero_grad(set_to_none=True);pred=forward(net,xb);loss=((pred-yb)**2).mean()
                assert torch.isfinite(loss)
                loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);optim.step()
                total+=float(loss.detach())*len(xb);count+=len(xb)
            log.append(dict(epoch=epoch+1,train_mse=total/count,elapsed_seconds=time.time()-t))
            dump(dest/'training.json',log)
            if (epoch+1)%5==0:print(a.one,epoch+1,round(total/count,5),flush=True)
        ck=dest/'model.pt';torch.save(net.state_dict(),ck)
        dump(dest/'done.json',dict(sha256=sha(ck),epochs=40,parameters=sum(p.numel() for p in net.parameters()),seconds=time.time()-t))
        print('FROZEN',a.one,flush=True);return
    configs={n:config(n).to_dict() for n in NAMES}
    protocol=dict(configs=configs,source_sha256=sha(OLD/'subset.csv'),audit_sha256=sha(OLD/'data_audit.json'),
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=HOME,text=True).strip(),
        source_hashes={str(p.relative_to(HOME)):sha(p) for folder in ['models','layers'] for p in (HOME/folder).rglob('*.py')},
        runner_sha256=sha(Path(__file__)),adapter_sha256=sha(HOME/'run_agtrup_timemixer_pdm.py'),window=WINDOW,timemixer='PDM blocks restored, last-time regression',rule='Train-only StandardScaler, same endpoints as prior experiment, 8192 samples/epoch, AdamW, gradient clip1, final epoch40; freeze all models before testing.',
        limitations='Single-seed fixed-budget exploratory comparison. External implementations; no per-model tuning. Historical test has already been inspected. Parameter counts differ.')
    if (ROOT/'protocol.json').exists():assert json.loads((ROOT/'protocol.json').read_text())==protocol
    else:dump(ROOT/'protocol.json',protocol)
    def launch(name,smoke=False):
        subprocess.run([sys.executable,str(Path(__file__).resolve()),'--one',name]+(['--smoke'] if smoke else []),cwd=HOME,check=True)
    if not a.evaluate_only:
        for name in NAMES:launch(name,True)
        if a.smoke:return
        with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(launch,NAMES))
    frozen={n:json.loads((ROOT/n/'done.json').read_text()) for n in NAMES};dump(ROOT/'frozen_checkpoints.json',frozen)
    if a.train_only:return
    raw,x,y,ids,mean,std=data();rows=[]
    for name in NAMES:
        ck=ROOT/name/'model.pt';assert sha(ck)==frozen[name]['sha256']
        net=build_model(name,config(name));net.load_state_dict(torch.load(ck,weights_only=True,map_location='cpu'));net.eval()
        with torch.no_grad():p=torch.cat([forward(net,xb,'test') for xb,_ in batches(x,y,ids[1])]).numpy()*std[-1]+mean[-1]
        truth=raw.T1_PO4.iloc[ids[1]].to_numpy()
        frame=pd.DataFrame(dict(row_index=ids[1],date=raw.date.iloc[ids[1]].to_numpy(),truth=truth,prediction=p))
        frame.to_csv(ROOT/f'{name}_test_predictions.csv',index=False)
        loaded=pd.read_csv(ROOT/f'{name}_test_predictions.csv');s=score(loaded.truth.to_numpy(),loaded.prediction.to_numpy())
        assert np.array_equal(loaded.row_index,ids[1])
        rows.append(dict(model='InduTS_'+name,**s,parameters=frozen[name]['parameters']))
    for name in ['full','supervised','transformer','ridge']:
        frame=pd.read_csv(OLD/f'{name}_test_predictions.csv');assert np.array_equal(frame.row_index,ids[1])
        assert np.allclose(frame.truth,raw.T1_PO4.iloc[ids[1]],atol=1e-5)
        rows.append(dict(model='existing_'+name,**score(frame.truth.to_numpy(),frame.prediction.to_numpy())))
        print('EVALUATED',name,rows[-1]['RMSE'],flush=True)
    table=pd.DataFrame(rows).sort_values('RMSE');table.to_csv(ROOT/'metrics.csv',index=False)
    dump(ROOT/'verification.json',dict(same_test_endpoints=len(ids[1]),no_quality_input=True,no_validation=True,metrics_recomputed_from_exports=True,all_frozen_before_test=True))
    lines=['# Agtrup full range: external baseline comparison','',protocol['rule'],'',protocol['limitations'],'','|Model|RMSE|MAE|R2|','|---|---:|---:|---:|']
    for row in table.to_dict('records'):lines.append(f"|{row['model']}|{row['RMSE']:.6f}|{row['MAE']:.6f}|{row['R2']:.6f}|")
    (ROOT/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8');print(table.to_string(index=False),flush=True)

if __name__=='__main__':main()
