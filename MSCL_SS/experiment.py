"""One training engine shared by single runs, comparisons and ablations."""
import argparse
import contextlib
import copy
import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
import torch
from filelock import FileLock
from settings import HOME, ABLATIONS, BASELINES, EXTERNAL, parser, recipes
sys.path.insert(0,str(HOME/'core'))
from trainer import train_variant, evaluate, metrics
from model import SequenceBaseline
from multiscale_model import MultiScaleSegmentTransformer
from data_pipeline import Data, sha

def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf8')

def read(path):return json.loads(Path(path).read_text(encoding='utf8'))

class TrainingConsole:
    """Keep complete JSON logs on disk and readable epoch metrics on the console."""
    def __init__(self, logfile, console, method, epochs):
        self.logfile=logfile;self.console=console;self.method=method;self.epochs=epochs;self.pending=''

    def write(self, text):
        self.logfile.write(text);self.logfile.flush();self.pending+=text
        while '\n' in self.pending:
            line,self.pending=self.pending.split('\n',1)
            try:
                row=json.loads(line[line.index('{'):])
                if 'train_rmse' not in row:raise ValueError()
                line=(f"[{self.method}] Epoch {row['epoch']:03d}/{self.epochs}  "
                      f"Train RMSE={row['train_rmse']:.6f}  MAE={row['train_mae']:.6f}  "
                      f"R2={row['train_r2']:.6f}  lr={row['learning_rate']:.3g}")
            except (ValueError,KeyError):pass
            self.console.write(line+'\n');self.console.flush()
        return len(text)

    def flush(self):
        self.logfile.flush();self.console.flush()

def load_model(path):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    if ck['model_type']=='library':
        from library_models import LibraryModel
        cls=LibraryModel
    else:cls=SequenceBaseline if ck['model_type']=='sequence' else MultiScaleSegmentTransformer
    model=cls(**ck['model_config']);model.load_state_dict(ck['state_dict']);model.eval()
    return model,ck

class Experiment:
    def __init__(self,a,methods,seeds):
        self.a=a;self.methods=list(dict.fromkeys(methods));self.seeds=list(dict.fromkeys(seeds));self.recipes=recipes(a)
        self.root=(a.out or HOME/'results'/f'{a.dataset}_{"smoke" if a.smoke else "experiment"}').resolve()
        self.data=Data(a,self.recipes['history']);self.root.mkdir(parents=True,exist_ok=True)
        # Strip nonportable legacy paths and refresh recorded split metadata.
        for cfg in self.recipes.values():
            cfg.update(data=str(self.data.path),out=None,seed=None,row_ranges=[[0,self.data.cut],[self.data.cut,len(self.data.raw)]],
                       ratios=[a.train_ratio,1-a.train_ratio],current_anchor_checkpoint=None)
        protocol=dict(dataset=a.dataset,recipes=self.recipes,data=self.data.info,smoke=a.smoke,
                      source_hashes={str(p.relative_to(HOME)):sha(p) for p in sorted(HOME.rglob('*.py')) if 'results' not in p.parts},
                      baseline_note='Lowercase transformer/lstm: standalone SequenceBaseline. Uppercase Transformer and TCN/MSACNN/DLinear/PatchTST: original InduTS-SS library architectures with dataset-specific budgets. Classical hyperparameters are explicit in recipes.baseline; PTA restores its original SVR recipe, not a test-selected new setting.')
        if any(m in EXTERNAL for m in self.methods):
            from library_models import REPO, resolved_config
            protocol['library_sources']={str(p.relative_to(REPO)):sha(p) for directory in ['models','layers'] for p in sorted((REPO/directory).rglob('*.py'))}
            protocol['library_path']=str(REPO)
            # Resolve/import now, before expensive training, to fail early on missing dependencies.
            for m in self.methods:
                if m in EXTERNAL:resolved_config(m,{**self.recipes['baseline'],'seed':self.seeds[0]},self.data.info)
        p=self.root/'protocol.json'
        if p.exists() and read(p)!=protocol:
            raise ValueError(f'Output configuration/data/source differs: use a NEW --out directory: {self.root}')
        save(p,protocol);save(self.root/'data_audit.json',self.data.info)
        print(json.dumps(dict(output=str(self.root),data=self.data.info['split_windows'],
                             scales=self.recipes['history']['multiscale_windows'],
                             history_epochs=self.recipes['history']['epochs'],current_epochs=self.recipes['current']['epochs']),indent=2),flush=True)

    def folder(self,seed,method):return self.root/f'seed_{seed}'/method

    def config(self,seed,method):
        stage='current' if method=='current_only' else 'baseline' if method in ['transformer','lstm','ridge','svr',*EXTERNAL] else 'history'
        cfg=copy.deepcopy(self.recipes[stage]);variant={'current_only':'transformer','fixed_segments':'no_segmentation'}.get(method,method)
        if method.startswith('no_contrast') or method=='no_auxiliary_losses':variant='no_contrast'
        if method=='no_dynamic_compatibility':variant='full';cfg['relation_trial']='residual_soft'
        if method in ['no_contrast_no_alignment','no_auxiliary_losses']:cfg['alignment_weight']=0.
        if method=='no_auxiliary_losses':cfg['reconstruction_weight']=0.
        cfg.update(seed=seed,out=str(self.folder(seed,method)),variants=[variant])
        if stage=='history':
            cfg['current_anchor_checkpoint']=str(self.folder(seed,'current_only')/'transformer/model.pt')
            if self.a.dataset=='water':cfg['history_correction_limit']=read(self.root/f'seed_{seed}/calibration.json')['bound']
        return cfg

    def fit(self,seed,method):
        cfg=self.config(seed,method);folder=self.folder(seed,method);folder.mkdir(parents=True,exist_ok=True)
        with FileLock(str(folder/'training.lock')):
            if (folder/'done.json').exists():
                done=read(folder/'done.json')
                if read(folder/'config.json')!=cfg or sha(done['checkpoint'])!=done['sha256']:raise ValueError('Stale/tampered checkpoint')
                print('REUSE',seed,method,flush=True);return done
            save(folder/'config.json',cfg);start=time.time();print('TRAIN',seed,method,flush=True)
            if method in EXTERNAL:
                from library_models import fit_library
                with (folder/'console.log').open('w',encoding='utf8') as log:
                    with contextlib.redirect_stdout(TrainingConsole(log,sys.stdout,method,cfg['epochs'])):
                        path=fit_library(method,self.data.datasets(cfg['window']),self.data.info,cfg)
            elif method in ['ridge','svr']:
                from sklearn.linear_model import Ridge
                from sklearn.svm import SVR
                import joblib
                model=Ridge(alpha=cfg['ridge_alpha']) if method=='ridge' else SVR(C=cfg['svr_c'],epsilon=cfg['svr_epsilon'],gamma=cfg['svr_gamma'])
                model.fit(self.data.x[self.data.ids[0]].numpy(),self.data.y[self.data.ids[0]].numpy())
                path=folder/'model.joblib';joblib.dump(model,path)
            else:
                ds=self.data.datasets(cfg['window'])
                with (folder/'console.log').open('w',encoding='utf8') as log:
                    console=TrainingConsole(log,sys.stdout,method,cfg['epochs'])
                    with contextlib.redirect_stdout(console):
                        train_variant(cfg['variants'][0],ds,self.data.info,argparse.Namespace(**cfg),torch.device('cpu'),False,validation_free=True)
                path=folder/cfg['variants'][0]/'model.pt'
                ck=torch.load(path,map_location='cpu',weights_only=True)
                assert ck['best_epoch']==cfg['epochs']
                if cfg['current_anchor_checkpoint']:
                    anchor=torch.load(cfg['current_anchor_checkpoint'],map_location='cpu',weights_only=True)
                    for key,value in anchor['state_dict'].items():
                        torch.testing.assert_close(value,ck['state_dict']['current_anchor.'+key],rtol=0,atol=0)
                log=pd.read_json(path.parent/'training.json')
                assert log.validation_mse.isna().all()
                if cfg['variants'][0]=='no_contrast':
                    assert (log[['contrastive_loss','quality_contrastive_loss','cross_length_loss']]==0).all().all()
            done=dict(checkpoint=str(path),sha256=sha(path),seconds=time.time()-start)
            save(folder/'done.json',done);return done

    def calibrate(self,seed):
        net,ck=load_model(self.folder(seed,'current_only')/'transformer/model.pt')
        y,p,_,ids=evaluate(net,self.data.datasets(1)[0],torch.device('cpu'),False)
        q=float(np.quantile(abs(y-p),.9))
        save(self.root/f'seed_{seed}/calibration.json',dict(bound=float(np.clip(q,.3,2.)),train_abs_residual_q90=q,n_train=len(ids)))

    def run(self):
        if self.a.dry_run:return
        frozen={}
        needs_anchor=any(m not in ['transformer','lstm','ridge','svr',*EXTERNAL] for m in self.methods)
        for seed in self.seeds:
            if needs_anchor:
                self.fit(seed,'current_only')
                if self.a.dataset=='water':self.calibrate(seed)
            for method in self.methods:frozen[f'{seed}/{method}']=self.fit(seed,method)
        # Test only after every requested checkpoint has been trained and frozen.
        save(self.root/'frozen_checkpoints.json',frozen);rows=[]
        for seed in self.seeds:
            for method in self.methods:
                rec=frozen[f'{seed}/{method}'];assert sha(rec['checkpoint'])==rec['sha256']
                cfg=self.config(seed,method);ids=self.data.ids[1]
                if method in ['ridge','svr']:
                    import joblib
                    model=joblib.load(rec['checkpoint']);p=model.predict(self.data.x[ids].numpy())
                else:
                    net,ck=load_model(rec['checkpoint'])
                    _,p,_,actual=evaluate(net,self.data.datasets(cfg['window'])[2],torch.device('cpu'),ck['adaptive'])
                    np.testing.assert_array_equal(actual,ids)
                p=p*self.data.info['std'][-1]+self.data.info['mean'][-1]
                truth=self.data.raw.iloc[ids][self.data.info['target']].to_numpy(dtype=float)
                assert np.isfinite(p).all()
                pred=pd.DataFrame(dict(row_index=ids,source_row_index=self.data.source_rows[ids],truth=truth,prediction=p))
                if self.data.time is not None:pred['date']=self.data.time.iloc[ids].to_numpy()
                pred.to_csv(self.folder(seed,method)/'predictions.csv',index=False)
                rows.append(dict(group=method,seed=seed,n_test=len(ids),training_seconds=rec['seconds'],
                                 **{k.lower():v for k,v in metrics(truth,p).items()}))
        table=pd.DataFrame(rows);table.to_csv(self.root/'metrics.csv',index=False)
        from visualize_results import summarize, plot_results
        summarize(self.root);plot_results(self.root)
        print(table.to_string(index=False),flush=True)

def main(comparison=False):
    a=parser(comparison).parse_args();torch.set_num_threads(a.threads)
    methods=(a.methods or (ABLATIONS if a.suite=='ablation' else BASELINES if a.suite=='baseline' else list(dict.fromkeys(ABLATIONS+BASELINES)))) if comparison else [a.method]
    seeds=a.seeds if comparison else [a.seed]
    Experiment(a,methods,seeds).run()
