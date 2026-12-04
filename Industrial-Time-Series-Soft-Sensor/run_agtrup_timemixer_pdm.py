"""Explicitly corrected TimeMixer soft-sensor branch, same fixed protocol."""
import sys,json,time,hashlib,random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import run_agtrup_comparison as base
from models.TimeMixer.model_arch import Model

class TimeMixerPDM(Model):
    def soft_sensor(self,x_enc,x_mark_enc,x_dec,x_mark_dec):
        scales,_=self._Model__multi_scale_process_inputs(x_enc,None)
        xs=[self.normalize_layers[i](v,'norm') for i,v in enumerate(scales)]
        xs=self.pre_enc(xs)
        enc=[self.enc_embedding(v,None) for v in xs[0]]
        for block in self.pdm_blocks:enc=block(enc)
        return self.projection_layer(enc[0][:,-1,:])

def main():
    torch.set_num_threads(2);random.seed(42);np.random.seed(42);torch.manual_seed(42)
    dest=base.ROOT/'TimeMixer_PDM';dest.mkdir(parents=True,exist_ok=True)
    cfg=base.config('TimeMixer');net=TimeMixerPDM(cfg)
    raw,x,y,ids,mean,std=base.data()
    opt=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.0005)
    proto=dict(config=cfg.to_dict(),correction='Call all PDM blocks between multiscale embedding and final-time projection. Original repository soft_sensor omits these blocks.',source_sha256=base.sha(Path(__file__)),data_sha256=base.sha(base.OLD/'subset.csv'))
    if (dest/'protocol.json').exists():assert json.loads((dest/'protocol.json').read_text())==proto
    else:base.dump(dest/'protocol.json',proto)
    if '--evaluate' not in sys.argv:
        if (dest/'done.json').exists():return
        # Probe without changing the initial weights or optimizer state.
        xb,yb=next(base.batches(x,y,ids[0][:8]));pred=base.forward(net,xb)
        loss=((pred-yb)**2).mean();loss.backward()
        assert all(any(p.grad is not None and p.grad.abs().sum()>0 for p in block.parameters()) for block in net.pdm_blocks)
        assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
        net.zero_grad(set_to_none=True);torch.manual_seed(42)
        rng=np.random.default_rng(42);log=[];t=time.time()
        for epoch in range(40):
            net.train();total=0.;count=0
            for xb,yb in base.batches(x,y,rng.choice(ids[0],8192,replace=False)):
                opt.zero_grad(set_to_none=True);pred=base.forward(net,xb);loss=((pred-yb)**2).mean()
                assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
                total+=float(loss.detach())*len(xb);count+=len(xb)
            log.append(dict(epoch=epoch+1,train_mse=total/count,elapsed_seconds=time.time()-t));base.dump(dest/'training.json',log)
            if (epoch+1)%5==0:print('TimeMixer_PDM',epoch+1,round(total/count,5),flush=True)
        torch.save(net.state_dict(),dest/'model.pt');base.dump(dest/'done.json',dict(sha256=base.sha(dest/'model.pt'),epochs=40))
        return
    assert (base.ROOT/'frozen_checkpoints.json').exists()
    assert base.sha(dest/'model.pt')==json.loads((dest/'done.json').read_text())['sha256']
    net.load_state_dict(torch.load(dest/'model.pt',weights_only=True));net.eval()
    with torch.no_grad():p=torch.cat([base.forward(net,xb,'test') for xb,_ in base.batches(x,y,ids[1])]).numpy()*std[-1]+mean[-1]
    truth=raw.T1_PO4.iloc[ids[1]].to_numpy();frame=pd.DataFrame(dict(row_index=ids[1],date=raw.date.iloc[ids[1]].to_numpy(),truth=truth,prediction=p))
    frame.to_csv(dest/'test_predictions.csv',index=False);loaded=pd.read_csv(dest/'test_predictions.csv')
    metrics=base.score(loaded.truth.to_numpy(),loaded.prediction.to_numpy());base.dump(dest/'metrics.json',metrics);print(metrics,flush=True)

if __name__=='__main__':main()
