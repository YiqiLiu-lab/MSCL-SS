"""Causal windows, identical endpoints, train-only normalization."""
import hashlib
from decimal import Decimal
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from settings import DATASETS

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

class Data:
    def __init__(self,a,recipe):
        self.path=Path(a.data or DATASETS[a.dataset]['path']).resolve()
        if not self.path.exists():raise FileNotFoundError(f'{self.path}; use --data to specify the file')
        raw=pd.read_excel(self.path,sheet_name=recipe.get('sheet') or 0) if self.path.suffix.lower() in ['.xlsx','.xls'] else pd.read_csv(self.path)
        raw.columns=raw.columns.str.strip()
        self.source_rows=np.arange(len(raw))
        time=None
        if a.dataset=='water':
            time=pd.to_datetime(raw['date'],utc=True,errors='raise')
            start=pd.Timestamp(a.start or DATASETS['water']['start'],tz='UTC')
            end=pd.Timestamp(a.end or DATASETS['water']['end'],tz='UTC')
            keep=(time>=start)&(time<end)
            self.source_rows=self.source_rows[keep.to_numpy()]
            raw=raw.loc[keep].reset_index(drop=True);time=time.loc[keep].reset_index(drop=True)
            if not time.is_monotonic_increasing or time.duplicated().any() or (time.diff().dropna()!=pd.Timedelta(minutes=2)).any():
                raise ValueError('Water data must have uninterrupted increasing 2-minute timestamps; do not bridge gaps')
        self.raw=raw;self.time=time
        features=recipe['features'];target=recipe['target']
        if target in features or len(set(features))!=len(features):raise ValueError('Invalid feature columns')
        values=raw[features+[target]].to_numpy(dtype=np.float32)
        if not np.isfinite(values).all():raise ValueError('Nonfinite data: explicit causal missing-data policy required')
        if not 0<a.train_ratio<1:raise ValueError('train-ratio must be between 0 and 1')
        self.cut=int(Decimal(len(raw))*Decimal(str(a.train_ratio)));self.window=max(recipe['multiscale_windows'])
        if min(self.cut,len(raw)-self.cut)<=self.window:raise ValueError('Split too short for history windows')
        mean=values[:self.cut].mean(0);std=np.maximum(values[:self.cut].std(0),1e-6)
        z=(values-mean)/std;self.x=torch.tensor(z[:,:-1]);self.y=torch.tensor(z[:,-1])
        self.ids=[np.arange(self.window-1,self.cut),np.arange(self.cut+self.window-1,len(raw))]
        train_records=set(map(tuple,values[:self.cut]))
        seen=sum(tuple(values[i]) in train_records for i in self.ids[1])
        self.info=dict(rows=len(raw),features=features,target=target,mean=mean.tolist(),std=std.tolist(),
                       split_raw_rows=[self.cut,0,len(raw)-self.cut],split_windows=[len(self.ids[0]),0,len(self.ids[1])],
                       sha256=sha(self.path),source=str(self.path),test_record_seen_train=int(seen),
                       date_start=str(time.iloc[0]) if time is not None else None,
                       date_end=str(time.iloc[-1]) if time is not None else None,
                       train_only_scaling=True,partition_crossing_windows=False)

    def datasets(self,window):
        from trainer import Windows
        ds=[Windows(self.x,self.y,0,self.cut,window),None,Windows(self.x,self.y,self.cut,len(self.raw),window)]
        ds[0].ids=self.ids[0];ds[2].ids=self.ids[1]
        return ds
