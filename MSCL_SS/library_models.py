"""Adapt original InduTS-SS model packages to our fixed soft-sensor protocol."""
import json
import os
from pathlib import Path
import random
import sys
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, RandomSampler

REPO=Path(os.environ.get('INDUTS_REPO',str(Path(__file__).resolve().parent.parent/'Industrial-Time-Series-Soft-Sensor'))).resolve()

def package(name):
    if not (REPO/'models/registry.py').exists():
        raise FileNotFoundError(f'Model library missing: {REPO}. Place Industrial-Time-Series-Soft-Sensor beside MSCL_SS or set INDUTS_REPO.')
    if str(REPO) not in sys.path:sys.path.insert(0,str(REPO))
    from models.registry import get_model_package
    p=get_model_package(name)
    return p

def resolved_config(name,cfg,info):
    c=package(name).MODEL_CONFIG()
    updates=dict(model=name,task='soft_sensor',C_in=len(info['features']),enc_in=len(info['features']),
        dec_in=len(info['features']),C_out=1,seq_len=cfg['window'],label_len=0,pred_len=1,
        d_model=cfg['dim'],d_ff=cfg['dim']*cfg['ff_multiplier'],n_heads=cfg['heads'],
        e_layers=cfg['local_layers']+cfg['history_layers'],dropout=cfg['dropout'],
        batch_size=cfg['batch_size'],epoch=cfg['epochs'],learning_rate=cfg['learning_rate'],
        weight_decay=cfg['weight_decay'],seed=cfg['seed'],device='cpu',use_cuda=False,num_workers=0,
        use_tensorboard=False,use_amp=False,lradj='none',data_path=cfg['data'],target=info['target'])
    # Patch geometry follows sampling-point context; do not select it on test results.
    if name=='PatchTST':updates.update(patch_len=min(8,cfg['window']),stride=4)
    for k,v in updates.items():
        if hasattr(c,k):setattr(c,k,v)
    c.validate()
    return c.to_dict()

class LibraryModel(nn.Module):
    def __init__(self,name,config):
        super().__init__();p=package(name);c=p.MODEL_CONFIG()
        for k,v in config.items():
            if hasattr(c,k):setattr(c,k,v)
        c.validate();self.net=p.Model(c);self.window=c.seq_len

    def forward(self,x,adaptive=False):
        y=self.net(x_enc=x,x_mark_enc=None,x_dec=None,x_mark_dec=None,batch_y=None,flag='train' if self.training else 'test')
        if not isinstance(y,torch.Tensor) or y.numel()!=len(x):raise ValueError(f'Expected one quality prediction per sample, got {type(y)}')
        return dict(prediction=y.reshape(-1),lengths=x.new_full((len(x),1),self.window))

def fit_library(name,datasets,info,cfg):
    from trainer import evaluate,metrics
    random.seed(cfg['seed']);np.random.seed(cfg['seed']);torch.manual_seed(cfg['seed']);torch.use_deterministic_algorithms(True)
    config=resolved_config(name,cfg,info);net=LibraryModel(name,config)
    folder=Path(cfg['out'])/name;folder.mkdir(parents=True,exist_ok=True)
    (folder/'library_config.json').write_text(json.dumps(config,indent=2),encoding='utf8')
    opt=torch.optim.AdamW(net.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    generator=torch.Generator().manual_seed(cfg['seed']);cap=cfg['train_samples_per_epoch'];ds=datasets[0]
    sampler=RandomSampler(ds,replacement=False,num_samples=min(cap,len(ds)),generator=generator) if cap>0 else None
    loader=DataLoader(ds,batch_size=cfg['batch_size'],sampler=sampler,shuffle=sampler is None,generator=generator)
    log=[]
    for epoch in range(cfg['epochs']):
        net.train();total=0.;count=0
        for x,y,_ in loader:
            opt.zero_grad(set_to_none=True);pred=net(x)['prediction'];loss=(pred-y).square().mean()
            if not torch.isfinite(loss):raise FloatingPointError(f'{name}: nonfinite loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),cfg['grad_clip'],error_if_nonfinite=True);opt.step()
            total+=float(loss.detach())*len(x);count+=len(x)
        with torch.random.fork_rng(devices=[]):ty,tp,_,_=evaluate(net,ds,torch.device('cpu'),False)
        m=metrics(ty*info['std'][-1]+info['mean'][-1],tp*info['std'][-1]+info['mean'][-1])
        row=dict(epoch=epoch+1,prediction_loss=total/count,train_rmse=m['RMSE'],train_mae=m['MAE'],train_r2=m['R2'],learning_rate=cfg['learning_rate'],validation_mse=None)
        log.append(row);pd.DataFrame(log).to_csv(folder/'training_progress.csv',index=False)
        print(name,json.dumps(row),flush=True)
    pd.DataFrame(log).to_json(folder/'training.json',orient='records',indent=2)
    path=folder/'model.pt'
    torch.save(dict(model_type='library',model_config=dict(name=name,config=config),state_dict=net.state_dict(),
                    adaptive=False,best_epoch=cfg['epochs'],training_config=cfg,features=info['features'],target=info['target'],mean=info['mean'],std=info['std']),path)
    clone=LibraryModel(name,config);clone.load_state_dict(torch.load(path,weights_only=True)['state_dict'])
    with torch.random.fork_rng(devices=[]):_,repeat,_,_=evaluate(clone,ds,torch.device('cpu'),False)
    np.testing.assert_allclose(tp,repeat,rtol=0,atol=1e-6)
    return path
