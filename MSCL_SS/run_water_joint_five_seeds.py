"""Paired five-seed v2 ablations, with identical 40+20 historical training budgets."""
from pathlib import Path
import argparse,contextlib,subprocess,sys,time,shutil
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import torch
import run_water_matched_joint_ablation as first
v2=first.v2
OUT=first.ROOT/'MSCL_SS/results/water_joint_five_seeds_20261027'
OLD=first.H/'runs/water_five_seed_ablation_v1'
SEEDS=[42,43,44,45,46]
GROUPS=['current_only','no_contrast','no_auxiliary','full']
VARIANTS={'no_contrast':'no_contrast','no_auxiliary':'adaptive_supervised','full':'full'}

def anchor_folder(seed):return first.V1/'current_only' if seed==42 else OLD/f'seed_{seed}/current_only'

def anchor(seed):
    folder=anchor_folder(seed);done=v2.read(folder/'done.json')
    assert v2.sha(done['checkpoint'])==done['sha256']
    ck=torch.load(done['checkpoint'],map_location='cpu',weights_only=True)
    cfg=ck['training_config'];ref=v2.read(first.V1/'current_only/config.json')
    for k in ref:
        if k not in ['out','seed','fit_protocol']:assert cfg[k]==ref[k],(seed,k)
    assert ck['best_epoch']==80 and cfg['seed']==seed
    net=v2.prior.SequenceBaseline(**ck['model_config']);net.load_state_dict(ck['state_dict']);net.eval()
    ds,info=v2.prior.datasets('final',True)
    y,p,_,ids=v2.evaluate(net,ds[0],torch.device('cpu'),False)
    bound=float(np.clip(np.quantile(abs(y-p),.9),.3,2.))
    return done,ck,bound

def cfg(seed,group,stage,checkpoint,bound):
    root=first.V1 if stage=='history' else first.V2
    c=v2.read(root/'full/config.json')
    c.update(seed=seed,out=str(OUT/f'seed_{seed}'/group/stage),variants=[VARIANTS[group]],
        current_anchor_checkpoint=checkpoint,history_correction_limit=bound,
        fit_protocol='Paired seeds42-46; shared current80epoch anchor; history40x4096 frozen +joint20x4096; final epochs; all hyperparameters fixed; train residual q90 bound.')
    if group=='no_auxiliary':c.update({k:0. for k in first.LOSS_KEYS})
    if stage=='joint':c['init_checkpoint']=str(OUT/f'seed_{seed}'/group/'history'/VARIANTS[group]/'model.pt')
    return c

def run_seed(seed):
    torch.set_num_threads(1)
    done,ac,bound=anchor(seed);root=OUT/f'seed_{seed}';root.mkdir(parents=True,exist_ok=True)
    v2.save(root/'anchor.json',dict(**done,bound=bound,seed=seed,config_verified=True))
    if seed==42:return
    ds,info=v2.prior.datasets('final')
    for group in GROUPS[1:]:
        for stage in ['history','joint']:
            c=cfg(seed,group,stage,done['checkpoint'],bound);folder=Path(c['out']);folder.mkdir(parents=True,exist_ok=True)
            if (folder/'done.json').exists():
                cached=v2.read(folder/'done.json');assert v2.sha(cached['checkpoint'])==cached['sha256'];assert v2.read(folder/'config.json')==c;continue
            v2.save(folder/'config.json',c);start=time.time();print('START',seed,group,stage,flush=True)
            fn=v2.prior.train_variant if stage=='history' else v2.train_variant
            with (folder/'console.log').open('w',encoding='utf8') as log,contextlib.redirect_stdout(log):
                fn(VARIANTS[group],ds,info,argparse.Namespace(**c),torch.device('cpu'),False,validation_free=True)
            path=folder/VARIANTS[group]/'model.pt';ck=torch.load(path,map_location='cpu',weights_only=True)
            assert ck['best_epoch']==c['epochs'] and ck['training_config']['seed']==seed
            delta=max(float((v-ck['state_dict']['current_anchor.'+k]).abs().max()) for k,v in ac['state_dict'].items())
            assert (delta==0) if stage=='history' else (delta>0)
            log=pd.read_json(path.parent/'training.json');assert len(log)==c['epochs'] and log.validation_mse.isna().all()
            keys=['contrastive_loss','quality_contrastive_loss','cross_length_loss']
            if group=='no_auxiliary':keys+=['reconstruction_loss','alignment_loss']
            for key in keys:
                if group=='full':assert (log[key].iloc[9:]>0).all(),(seed,group,stage,key)
                else:assert (log[key]==0).all(),(seed,group,stage,key)
            v2.save(folder/'done.json',dict(checkpoint=str(path),sha256=v2.sha(path),seconds=time.time()-start,
                current_parameter_max_change=delta,losses_verified=True))
            print('DONE',seed,group,stage,round(time.time()-start),flush=True)

def record(seed,group):
    if group=='current_only':return v2.read(anchor_folder(seed)/'done.json')
    if seed==42:
        folder=first.OUT/'no_auxiliary/joint' if group=='no_auxiliary' else first.V2/group
    else:folder=OUT/f'seed_{seed}'/group/'joint'
    return v2.read(folder/'done.json')

def assess():
    allrecords={f'{s}/{g}':record(s,g) for s in SEEDS for g in GROUPS}
    for rec in allrecords.values():assert v2.sha(rec['checkpoint'])==rec['sha256']
    v2.save(OUT/'frozen_checkpoints.json',allrecords)
    rows=[];ref=None
    for seed in SEEDS:
        for group in GROUPS:
            rec=allrecords[f'{seed}/{group}'];net,ck=(v2.prior.load if group=='current_only' else v2.load)(rec['checkpoint'])
            ds,info=v2.prior.datasets('final',group=='current_only')
            y,p,_,ids=v2.evaluate(net,ds[2],torch.device('cpu'),ck['adaptive'])
            y=y*info['std'][-1]+info['mean'][-1];p=p*info['std'][-1]+info['mean'][-1]
            np.testing.assert_array_equal(ids,np.arange(31343,44640))
            if ref is None:ref=y
            np.testing.assert_allclose(y,ref,atol=1e-6,rtol=0)
            folder=OUT/f'seed_{seed}'/group;folder.mkdir(exist_ok=True)
            pd.DataFrame(dict(row_index=ids,truth=y,prediction=p)).to_csv(folder/'predictions.csv',index=False)
            rows.append(dict(group=group,seed=seed,**v2.metrics(y,p)))
    df=pd.DataFrame(rows);df.to_csv(OUT/'metrics.csv',index=False)
    stats=df.groupby('group')[['RMSE','MAE','R2']].agg(['mean','std']).reindex(GROUPS)
    stats.columns=['_'.join(v) for v in stats.columns];stats.to_csv(OUT/'summary.csv')
    pivot=df.pivot(index='group',columns='seed',values='RMSE').reindex(GROUPS);pivot.to_csv(OUT/'rmse_by_seed.csv')
    paired=[]
    for group in GROUPS[:-1]:
        diff=pivot.loc[group]-pivot.loc['full']
        paired.append(dict(group=group,rmse_difference_mean=diff.mean(),full_better_seeds=int((diff>0).sum())))
    pd.DataFrame(paired).to_csv(OUT/'paired_differences.csv',index=False)
    explanation='污水2022年12月至2023年1月；种子42—46；相同13297个测试终点。当前80轮预训练；三种历史模型均40轮冻结训练＋20轮联合微调，每轮4096窗口；联合阶段当前学习率1e-5、历史1e-4、当前预热3轮。原始阶段历史学习率3e-4。每种子共用当前分支，残差上限按相同训练残差q90规则校准。全部使用最终轮次。种子42核验后复用，43—46从当前分支起训练。'
    limits='这是旧v2联合微调模型：未启用后来窗口级dynamic_soft动态相容性，不包含该项消融。此前区间经过探索；五种子衡量训练随机性，不是五个独立工况。'
    (OUT/'report.html').write_text('<meta charset="utf-8"><style>body{font:16px Arial;max-width:1150px;margin:30px auto;line-height:1.6}td,th{padding:8px}</style><h1>污水统一联合微调设置：五种子消融</h1><p>'+explanation+'</p><h2>汇总</h2>'+stats.to_html(float_format=lambda x:f'{x:.6f}')+'<h2>各种子RMSE</h2>'+pivot.to_html(float_format=lambda x:f'{x:.6f}')+'<h2>配对差值</h2>'+pd.DataFrame(paired).to_html(index=False)+'<p>'+limits+'</p>',encoding='utf8')
    (OUT/'README.txt').write_text(explanation+'\n'+limits,encoding='utf8')
    v2.save(OUT/'verification.json',dict(source_hashes=first.verify_sources(),seeds=SEEDS,models=20,common_endpoints=True,
        training_budgets_matched=True,all_checkpoints_ready_before_assessment=True))
    print(stats.to_string(),flush=True);print(pivot.to_string(),flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int);a=ap.parse_args();torch.set_num_threads(1)
    if a.seed is not None:run_seed(a.seed);return
    OUT.mkdir(parents=True,exist_ok=True)
    proto=dict(seeds=SEEDS,groups=GROUPS,sources=first.verify_sources(),runner_sha256=v2.sha(__file__),
        data_sha256=v2.sha(first.V1/'subset.csv'),selection='No tuning or test-based epoch selection; paired unchanged v2 protocol.')
    if (OUT/'protocol.json').exists():assert v2.read(OUT/'protocol.json')==proto
    else:v2.save(OUT/'protocol.json',proto)
    run_seed(42)
    def launch(s):subprocess.run([sys.executable,str(Path(__file__).resolve()),'--seed',str(s)],check=True)
    with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(launch,SEEDS[1:]))
    assess()

if __name__=='__main__':main()
