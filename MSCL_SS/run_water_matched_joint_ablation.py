"""Seed42 ablations matched to the archived v2 comparison model, without mixing versions."""
from pathlib import Path
import argparse, contextlib, importlib.util, json, sys, time
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parents[1]
H=ROOT/'outputs/segment_contrast'
sys.path.insert(0,str(H));sys.path.insert(0,str(H/'anchor_v2'))
spec=importlib.util.spec_from_file_location('joint_previous',H/'anchor_v2/run_experiment.py')
v2=importlib.util.module_from_spec(spec);spec.loader.exec_module(v2)
OUT=ROOT/'MSCL_SS/results/water_matched_joint_ablation_20261027'
V1=H/'runs/agtrup_anchor_tuning_v1/final'
V2=H/'runs/agtrup_anchor_tuning_v2/final'
LOSS_KEYS=['contrastive_weight','quality_weight','cross_length_weight','reconstruction_weight','alignment_weight','warp_weight']

def verify_sources():
    proto=v2.read(V2.parent/'protocol.json')
    for f,d in proto['source_hashes'].items():assert v2.sha(f)==d,(f,'source changed')
    return proto['source_hashes']

def train(stage):
    folder=OUT/'no_auxiliary'/stage;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'done.json').exists():
        d=v2.read(folder/'done.json');assert v2.sha(d['checkpoint'])==d['sha256'];return
    c=v2.read((V1 if stage=='history' else V2)/'full/config.json')
    c.update(out=str(folder),variants=['adaptive_supervised'],fit_protocol='Matched v2 ablation: seed42; current80; frozen history40x4096; joint20x4096 with3epoch current warmup. No auxiliary losses in either historical stage. Final epochs only.')
    c.update({key:0. for key in LOSS_KEYS})
    if stage=='joint':c['init_checkpoint']=str(OUT/'no_auxiliary/history/adaptive_supervised/model.pt')
    else:assert c['init_checkpoint'] is None
    v2.save(folder/'config.json',c)
    ds,info=v2.prior.datasets('final');start=time.time();print('START',stage,flush=True)
    fn=v2.prior.train_variant if stage=='history' else v2.train_variant
    with (folder/'console.log').open('w',encoding='utf8') as log,contextlib.redirect_stdout(log):
        fn('adaptive_supervised',ds,info,argparse.Namespace(**c),torch.device('cpu'),False,validation_free=True)
    path=folder/'adaptive_supervised/model.pt';ck=torch.load(path,map_location='cpu',weights_only=True)
    assert ck['best_epoch']==c['epochs']
    before=torch.load(c['current_anchor_checkpoint'],map_location='cpu',weights_only=True)['state_dict']
    change=max(float((value-ck['state_dict']['current_anchor.'+key]).abs().max()) for key,value in before.items())
    assert (change==0) if stage=='history' else (change>0)
    log=pd.read_json(path.parent/'training.json');assert len(log)==c['epochs']
    for key in ['contrastive_loss','quality_contrastive_loss','cross_length_loss','reconstruction_loss','alignment_loss']:
        assert (log[key]==0).all(),key
    v2.save(folder/'done.json',dict(checkpoint=str(path),sha256=v2.sha(path),seconds=time.time()-start,current_parameter_max_change=change,losses_disabled_verified=True))
    print('DONE',stage,round(time.time()-start),flush=True)

def assess():
    folders={'current_only':V1/'current_only','no_contrast':V2/'no_contrast',
             'no_auxiliary':OUT/'no_auxiliary/joint','full':V2/'full'}
    rows=[];audit={};reference=None
    for group,folder in folders.items():
        d=v2.read(folder/'done.json');assert v2.sha(d['checkpoint'])==d['sha256']
        net,ck=(v2.prior.load if group=='current_only' else v2.load)(d['checkpoint'])
        ds,info=v2.prior.datasets('final',group=='current_only')
        y,p,_,ids=v2.evaluate(net,ds[2],torch.device('cpu'),ck['adaptive'])
        y=y*info['std'][-1]+info['mean'][-1];p=p*info['std'][-1]+info['mean'][-1]
        np.testing.assert_array_equal(ids,np.arange(31343,44640))
        if reference is None:reference=y
        np.testing.assert_allclose(y,reference,atol=1e-6,rtol=0)
        dest=OUT/group;dest.mkdir(exist_ok=True)
        pd.DataFrame(dict(row_index=ids,truth=y,prediction=p)).to_csv(dest/'predictions.csv',index=False)
        rows.append(dict(configuration=group,seed=42,**v2.metrics(y,p)))
        audit[group]=dict(checkpoint=d['checkpoint'],sha256=d['sha256'],best_epoch=ck['best_epoch'])
    # Verify archived training lineage and matching settings in both history stages.
    for stage,root in [('history',V1),('joint',V2)]:
        full=v2.read(root/'full/config.json');no=v2.read(root/'no_contrast/config.json')
        for key in full:
            if key not in ['out','variants','init_checkpoint']:assert full[key]==no[key],(stage,key)
        for group in ['full','no_contrast']:
            done=v2.read(root/group/'done.json');assert v2.sha(done['checkpoint'])==done['sha256']
            ck=torch.load(done['checkpoint'],map_location='cpu',weights_only=True)
            assert ck['best_epoch']==(40 if stage=='history' else 20)
        if stage=='joint':
            for group in ['full','no_contrast']:
                cfg=v2.read(root/group/'config.json')
                assert Path(cfg['init_checkpoint']).resolve()==Path(v2.read(V1/group/'done.json')['checkpoint']).resolve()
    df=pd.DataFrame(rows);df.to_csv(OUT/'comparison.csv',index=False)
    assert abs(df.loc[df.configuration=='full','RMSE'].iloc[0]-.25744973294)<1e-6
    v2.save(OUT/'verification.json',dict(audit=audit,common_endpoints=True,source_hashes_verified=verify_sources(),
        no_dynamic_compatibility='Not applicable: archived v2 has dynamic_quality=False and ordinal residual contrast, not later dynamic_soft loss.',
        seeds=[42],historical_budget='40 frozen +20 joint,4096 windows/epoch',current_only='Common80epoch pretrained current branch; no historical training'))
    explanation='本表匹配方法对比中的旧v2模型。种子42；相同数据、测试13297终点、当前分支初始化；历史模型均40轮冻结训练＋20轮联合微调，每轮4096窗口。完整与无对比模型核验后复用；无辅助模型从头训练两个阶段。仅当前变量为共享80轮预训练基线。'
    limitation='旧v2未启用窗口级动态相容性，因此不能列“去动态相容性”；其残差对比也不同于后来的dynamic_soft版本。单种子结果不能与原五种子消融混用。'
    (OUT/'report.html').write_text('<meta charset="utf-8"><style>body{font:16px Arial;max-width:1000px;margin:35px auto;line-height:1.6}td,th{padding:10px}</style><h1>污水：统一联合微调设置的消融</h1><p>'+explanation+'</p>'+df.to_html(index=False,float_format=lambda x:f'{x:.6f}')+'<p>'+limitation+'</p>',encoding='utf8')
    (OUT/'README.txt').write_text(explanation+'\n'+limitation,encoding='utf8')
    print(df.to_string(index=False),flush=True)

def main():
    torch.set_num_threads(1);OUT.mkdir(parents=True,exist_ok=True)
    v2.save(OUT/'protocol.json',dict(seed=42,sources=verify_sources(),runner_sha256=v2.sha(__file__),
        changes='Disable all auxiliary objectives from first historical epoch; trainability, LR, windows and budgets copied from full v2.',
        missing_ablation='Dynamic compatibility is absent in original v2; no fictitious ablation.',test_selection=False))
    train('history');train('joint');assess()

if __name__=='__main__':main()
