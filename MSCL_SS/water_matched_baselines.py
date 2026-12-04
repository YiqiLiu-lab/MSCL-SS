"""Complete the GT comparator set on the archived wastewater seed42 protocol."""
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import joblib
import gt_strong_baselines as b

OUT=b.HOME/'results/water_matched_baselines_20261015'
RUNS=b.ROOT/'outputs/segment_contrast/runs'
DATA=RUNS/'agtrup_anchor_tuning_v1/final/subset.csv'
FEATURES=['IN_METAL_Q','T1_O2','METAL_Q','TEMPERATURE','IN_Q','MAX_CF','PROCESSPHASE_INLET','PROCESSPHASE_OUTLET']
CUT=31248
INNER=int(CUT*.7)
b.FEATURES=FEATURES
b.WINDOW=96

def arrays(fit,start,end,window):
    raw=pd.read_csv(DATA).rename(columns={'T1_PO4':'NOX'})
    return b.arrays(raw,fit,start,end,window)

def classical(method):
    tr=arrays(INNER,0,INNER,1);va=arrays(INNER,INNER,CUT,1)
    records=[]
    for i,c in enumerate(b.candidates(method)):
        print('SELECT',method,i,flush=True)
        rec=b.fit(method,c,42,tr,OUT/method/'selection'/str(i),va)
        records.append(dict(config=c,**rec))
    chosen=min(records,key=lambda r:r['validation']['rmse'])
    b.save(OUT/method/'selection.json',dict(candidates=records,chosen=chosen))
    print('REFIT',method,chosen['config'],flush=True)
    b.fit(method,chosen['config'],42,arrays(CUT,0,CUT,1),OUT/method/'seed_42')

def gru():
    folder=OUT/'GRU/seed_42';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'done.json').exists():return
    b.seed_all(42);x,y,ids,mean,std=arrays(CUT,0,CUT,96)
    cfg=dict(dim=64,lr=.0003,dropout=.05)
    net,_=b.make('GRU',cfg,42)
    opt=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.0005)
    gen=torch.Generator().manual_seed(42);logs=[];start=time.time()
    b.save(folder/'config.json',dict(params=cfg,epochs=40,samples_per_epoch=4096,batch_size=64,window=96,
        mean=mean.tolist(),std=std.tolist(),selection='Fixed budget matching archived LSTM/TCN; final epoch, no test selection.'))
    for epoch in range(1,41):
        net.train();total=0
        chosen=torch.randperm(len(x),generator=gen)[:4096]
        for batch in chosen.split(64):
            opt.zero_grad(set_to_none=True);p=net(x[batch]);loss=(p-y[batch]).square().mean()
            assert torch.isfinite(loss)
            loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
            total+=loss.item()*len(batch)
        logs.append(dict(epoch=epoch,optimization_rmse=(total/len(chosen))**.5*std[-1]))
        pd.DataFrame(logs).to_csv(folder/'training.csv',index=False)
        if epoch%5==0:print('GRU',logs[-1],flush=True)
    path=folder/'model.pt';torch.save(net.state_dict(),path)
    b.save(folder/'done.json',dict(checkpoint=str(path),sha256=b.sha(path),epochs=40,seconds=time.time()-start))

def report():
    raw=pd.read_csv(DATA);ids=np.arange(CUT+95,len(raw));truth=raw.T1_PO4.iloc[ids].to_numpy()
    rows=[];audit=[]
    old={
      'LSTM':RUNS/'agtrup_anchor_tuning_v2/lstm64_control/LSTM',
      'Transformer':RUNS/'agtrup_extended_search_v1/2022-12_2m/Transformer40',
      'TCN':RUNS/'agtrup_anchor_tuning_v2/baselines/TCN',
      'MSCL-SS':RUNS/'agtrup_anchor_tuning_v2/final/full'}
    for method,folder in old.items():
        rec=b.read(folder/'done.json');assert b.sha(rec['checkpoint'])==rec['sha256']
        prediction_path=folder/('predictions.csv' if (folder/'predictions.csv').exists() else 'test_predictions.csv')
        f=pd.read_csv(prediction_path)
        assert np.array_equal(f.row_index,ids) and np.allclose(f.truth,truth,atol=2e-6)
        pred=f.prediction.to_numpy();dest=OUT/method;dest.mkdir(exist_ok=True)
        pd.DataFrame(dict(row_index=ids,truth=truth,prediction=pred)).to_csv(dest/'predictions.csv',index=False)
        rows.append(dict(method=method,seed=42,**b.calc(truth,pred)))
        audit.append(dict(method=method,source=str(folder),checkpoint_verified=True,predictions_sha=b.sha(prediction_path)))
    for method in ['SVR','ExtraTrees','GRU']:
        folder=OUT/method/'seed_42';rec=b.read(folder/'done.json');assert b.sha(rec['checkpoint'])==rec['sha256']
        x,_,actual,mean,std=arrays(CUT,CUT,len(raw),96 if method=='GRU' else 1)
        assert np.array_equal(ids,actual)
        if method=='GRU':
            net,_=b.make('GRU',dict(dim=64,lr=.0003,dropout=.05),42)
            net.load_state_dict(torch.load(rec['checkpoint'],map_location='cpu',weights_only=True));pred=b.predict(net,x)
        else:pred=joblib.load(rec['checkpoint']).predict(x.numpy())
        pred=pred*std[-1]+mean[-1]
        pd.DataFrame(dict(row_index=ids,truth=truth,prediction=pred)).to_csv(folder/'predictions.csv',index=False)
        rows.append(dict(method=method,seed=42,**b.calc(truth,pred)))
        audit.append(dict(method=method,checkpoint_verified=True,test_endpoints=len(ids)))
    order=['SVR','LSTM','Transformer','TCN','GRU','ExtraTrees','MSCL-SS']
    table=pd.DataFrame(rows).set_index('method').loc[order].reset_index();table.to_csv(OUT/'comparison.csv',index=False)
    b.save(OUT/'verification.json',audit)
    note='2022年12月至2023年1月，44640条记录，8输入预测T1_PO4；时间70:30，测试13297个共同终点，seed42。SVR/ExtraTrees仅用当前8变量，与GT的输入形式一致；内部时间验证选4组参数后全训练区间拟合。GRU采用96步历史、隐藏64、40轮，每轮4096窗口。LSTM64/TCN/较强Transformer和完整模型复用同端点已保存预测。完整模型是v2联合微调版，历史累计60轮，当前分支并非始终冻结；不能与五种子20轮消融混用，也不能宣称等计算量或五种子结果。测试区间已有探索历史。'
    (OUT/'report.html').write_text('<meta charset="utf-8"><style>body{font:16px Arial;max-width:1000px;margin:30px auto;line-height:1.6}td,th{padding:9px;border:1px solid #ddd}table{border-collapse:collapse}</style><h1>污水：与GT一致的七种方法</h1><p>'+note+'</p>'+table.to_html(index=False,float_format=lambda x:f'{x:.6f}'),encoding='utf-8')
    (OUT/'README.txt').write_text(note,encoding='utf-8');print(table.to_string(index=False),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--report',action='store_true');args=p.parse_args()
    OUT.mkdir(exist_ok=True,parents=True);b.seed_all(42)
    proto=dict(data_sha=b.sha(DATA),source_sha=b.sha(__file__),helper_sha=b.sha(b.__file__),seed=42,cut=CUT,inner=INNER,methods=['SVR','ExtraTrees','GRU'],common_window=96)
    if (OUT/'protocol.json').exists():
        previous=b.read(OUT/'protocol.json')
        if previous['source_sha']!=proto['source_sha']:
            assert b.sha(OUT/'training_source.py')==previous['source_sha']
            b.save(OUT/'report_patch.json',dict(training_source_sha=previous['source_sha'],report_source_sha=proto['source_sha'],change='Read archived Transformer test_predictions.csv filename; training unchanged.'))
            proto['source_sha']=previous['source_sha']
        assert previous==proto
    else:b.save(OUT/'protocol.json',proto)
    if not args.report:
        classical('SVR');classical('ExtraTrees');gru()
    report()

if __name__=='__main__':main()
