#!/usr/bin/env python3
"""Causal same-person future-IMU regression on actual WearBCI synchronized recordings."""
import argparse, pathlib, json, hashlib, math, time
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from scipy.signal import butter,sosfilt
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset

P=pathlib.Path
PLACES=("head",)
EEG=("Fp1","Fp2","F7","F8","T3","T4","O1","O2")
IMU=("acc_x","acc_y","acc_z","gyro_x","gyro_y","gyro_z")
H=(.1,.25,.5)
SUBS=range(1,9)
GRID=(("eeg8-50",8,.5,"raw"),("eeg8-100",8,1.,"raw"),
      ("eeg16-50",16,.5,"raw"),("eeg16-100",16,1.,"raw"),
      ("eeg8-band",8,1.,"band"),("eeg8-low",8,1.,"low"))
SEED=0
EPOCHS=30
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def atomic(p,o):
 q=p.with_suffix(".tmp");q.write_text(json.dumps(o,indent=2)+"\n");q.replace(p)
def read(p,columns):
 d=pd.read_csv(p);assert list(d.columns)[1:]==list(columns),p.name
 t=pd.to_datetime(d.iloc[:,0]).astype("int64").to_numpy()
 x=d[list(columns)].to_numpy(np.float64)
 ok=np.isfinite(x).all(1)&(t!=np.iinfo(np.int64).min)
 t,x=t[ok],x[ok];dt=np.diff(t)
 meta=dict(rows=len(t),reverse=int(np.sum(dt<0)),duplicate=int(np.sum(dt==0)),
           negative_max_ms=float(max(0,-dt.min())/1e6) if len(dt) else None,positive_p99_ms=float(np.quantile(dt,.99)/1e6) if len(dt) else None,
           invalid=int((~ok).sum()))
 if len(t)<2:return t,x,meta
 order=np.argsort(t,kind="stable");t,x=t[order],x[order]
 keep=np.r_[np.diff(t)>0,True];return t[keep],x[keep],meta
def past(t,x,q,gap):
 i=np.searchsorted(t,q,side="right")-1
 if (i<0).any():return None
 if np.max(q-t[i])>gap:return None
 assert np.all(t[i]<=q)
 return x[i]
def target(t,x,a,b):
 i,j=np.searchsorted(t,[a,b],side="left")
 if j-i<3:return None
 if t[i]-a>70_000_000 or b-t[j-1]>70_000_000:return None
 assert (t[i:j]>=a).all() and (t[i:j]<b).all()
 return x[i:j].mean(0)
def build(subject,root,dest):
 files=[];skipped=[];X=[];L=[];I=[];Y=[];S=[];R=[];TT=[]
 for ep in sorted((root/"eeg").rglob("*.csv")):
  rel=ep.relative_to(root/"eeg")
  ips=[root/"imu"/p/rel for p in PLACES]
  if not all(p.exists() for p in ips):
   skipped.append(dict(path=str(rel),reason="IMU missing"));continue
  et,ex,em=read(ep,EEG); arr=[read(p,IMU) for p in ips]
  if len(et)<2 or any(len(t)<2 for t,x,m in arr):
   skipped.append(dict(path=str(rel),reason="empty or single-row signal"));continue
  lo=max([et[0]]+[t[0] for t,x,m in arr]);hi=min([et[-1]]+[t[-1] for t,x,m in arr])
  dur=hi-lo
  if dur<40e9:
   skipped.append(dict(path=str(rel),reason="common overlap <40s"));continue
  edges=[lo,lo+int(.6*dur),lo+int(.8*dur),hi]
  count=[0,0,0]; reject=[0,0,0];ri=len(files)
  for split in range(3):
   # Reserve 5s shift + 2s history; 0.6s target and 2s guard before split end.
   # A 2s stride yields nonoverlapping aligned EEG histories within each split.
   a=edges[split]+8_000_000_000;b=edges[split+1]-1_600_000_000
   for t in range(a,b,1_000_000_000):
    q=t-np.arange(499,-1,-1,dtype=np.int64)*4_000_000
    x=past(et,ex,q,20_000_000);lag=past(et,ex,q-5_000_000_000,20_000_000)
    # IMU history at 50 Hz, causal zero-order hold with strict age.
    iq=t-np.arange(99,-1,-1,dtype=np.int64)*20_000_000
    ix=[past(it,v,iq,150_000_000) for it,v,_ in arr]
    ys=[[target(it,v,t+int(h*1e9),t+int((h+.1)*1e9)) for it,v,_ in arr] for h in H]
    if x is None or lag is None or any(v is None for v in ix) or any(v is None for row in ys for v in row):
     reject[split]+=1;continue
    # Raw within-history centering only; no future signal used.
    X.append((x-x.mean(0)).T);L.append((lag-lag.mean(0)).T);I.append(np.concatenate(ix,axis=1))
    Y.append(np.stack([np.concatenate(row) for row in ys]))
    R.append(ri);S.append(split);TT.append(t-lo);count[split]+=1
  files.append(dict(path=str(rel),eeg_sha=sha(ep),imu_sha={p:sha(f) for p,f in zip(PLACES,ips)},
                    common_seconds=float(dur/1e9),eeg_meta=em,imu_meta={p:a[2] for p,a in zip(PLACES,arr)},
                    accepted=count,rejected=reject))
 assert X and all(k in S for k in (0,1,2))
 np.savez_compressed(dest/f"{subject:02d}-windows.npz",eeg=np.asarray(X,dtype="float32"),lag=np.asarray(L,dtype="float32"),
    imu=np.asarray(I,dtype="float32"),target=np.asarray(Y,dtype="float32"),split=np.asarray(S),record=np.asarray(R),relative_time_ns=np.asarray(TT))
 atomic(dest/f"{subject:02d}-audit.json",dict(subject=subject,records=files,skipped=skipped,n=np.bincount(S,minlength=3).tolist()))
 print("prepared",subject,np.bincount(S,minlength=3),flush=True)
class Net(nn.Module):
 """Compact TCFormer-inspired multiscale temporal conv + spatial filters + attention + TCN."""
 def __init__(self,w):
  super().__init__()
  self.temporal=nn.ModuleList([nn.Conv2d(1,w,(1,k),padding=(0,k//2),bias=False) for k in (15,31,63)])
  self.spatial=nn.Sequential(nn.Conv2d(3*w,3*w,(8,1),groups=3*w,bias=False),nn.BatchNorm2d(3*w),nn.ELU(),nn.AvgPool2d((1,10)),nn.Dropout(.2),nn.Conv2d(3*w,w,1))
  self.pos=nn.Parameter(torch.zeros(1,50,w))
  self.attn=nn.TransformerEncoderLayer(w,2,dim_feedforward=2*w,dropout=.15,batch_first=True,norm_first=True)
  self.tcn=nn.Sequential(nn.Conv1d(w,w,5,padding=2),nn.ELU(),nn.Conv1d(w,w,3,padding=2,dilation=2),nn.ELU())
  self.head=nn.Sequential(nn.Linear(2*w,2*w),nn.ELU(),nn.Linear(2*w,18))
 def forward(self,x):
  a=torch.cat([f(x[:,None]) for f in self.temporal],dim=1)
  a=self.spatial(a).squeeze(2).transpose(1,2)
  a=self.attn(a+self.pos); a=self.tcn(a.transpose(1,2))
  return self.head(torch.cat((a.mean(-1),a[:,:,-1]),dim=-1)).reshape(-1,3,6)
def signal(x,mode):
 if mode=="raw":return x
 sos=butter(4,[8,30] if mode=="band" else 4,btype="bandpass" if mode=="band" else "lowpass",fs=250,output="sos")
 return sosfilt(sos,x,axis=-1).astype(np.float32)
def nrm(pred,target,sd,mu,persistence=None):
 e=pred-target
 norm=e/sd
 mse=np.mean(norm**2,axis=0)
 ref=np.mean(((target-mu)/sd)**2,axis=0)
 raw=np.sqrt(np.mean(e**2,axis=0))
 out=dict(n=len(e),nrmse_by_h=np.sqrt(mse.mean(1)).tolist(),r2_by_h=(1-mse.mean(1)/np.maximum(ref.mean(1),1e-12)).tolist(),
          nrmse_by_place=np.sqrt(mse.reshape(3,1,6).mean(2)).tolist(),rmse_raw=raw.tolist())
 if persistence is not None:
  base=np.mean(((persistence-target)/sd)**2,axis=(0,2));out["skill_vs_persist_by_h"]=(1-mse.mean(1)/np.maximum(base,1e-12)).tolist()
 return out
def arrays(f):
 d=np.load(f,allow_pickle=False);return {k:d[k] for k in d.files}
def train_indices(d,fraction):
 ids=[]
 for rid in np.unique(d["record"]):
  z=np.flatnonzero((d["record"]==rid)&(d["split"]==0))
  ids.extend(z[:max(1,math.ceil(len(z)*fraction))])
 return np.array(ids,dtype=int)
def imu_features(imu):
 # 100 samples x 30 channels: 10 causal 200ms bins, plus last 100ms average.
 return np.concatenate((imu.reshape(len(imu),10,10,6).mean(2).reshape(len(imu),-1),
                        imu[:,-5:].mean(1)),1)
def fit(subject,d,dest,protocol):
 torch.set_num_threads(2); torch.manual_seed(SEED)
 tr=train_indices(d,1.0);va=np.flatnonzero(d["split"]==1)
 assert len(tr)>10 and len(va)>2
 y=d["target"]; mu=y[tr].mean(0);sd=y[tr].std(0).clip(1e-2)
 ix=imu_features(d["imu"]);im=ix[tr].mean(0);istd=ix[tr].std(0).clip(1e-2)
 reg=Ridge(alpha=100.).fit((ix[tr]-im)/istd,((y[tr]-mu)/sd).reshape(-1,18))
 base=dict(mu=mu,sd=sd,im=im,istd=istd,coef=reg.coef_,intercept=reg.intercept_)
 np.savez(dest/f"{subject:02d}-baseline.npz",**base)
 recs={}
 for name,w,frac,mode in GRID:
  f=dest/f"{subject:02d}-{name}.pt"
  meta=f.with_suffix(".json")
  if meta.exists():recs[name]=json.loads(meta.read_text());continue
  ids=train_indices(d,frac)
  # Every variant has its own training-only scaling; common metric SD for comparison.
  raw=signal(d["eeg"],mode)
  # Normalization learned only on that variant's fraction.
  mean=raw[ids].mean((0,2),keepdims=True);scale=raw[ids].std((0,2),keepdims=True).clip(1.)
  x=np.clip((raw-mean)/scale,-12,12).astype(np.float32)
  ym=y[ids].mean(0);ys=y[ids].std(0).clip(1e-2)
  target=((y-ym)/ys).astype(np.float32)
  torch.manual_seed(SEED);model=Net(w)
  opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
  gen=torch.Generator().manual_seed(SEED)
  loader=DataLoader(TensorDataset(torch.from_numpy(x[ids]),torch.from_numpy(target[ids])),batch_size=32,shuffle=True,generator=gen)
  best=float("inf");history=[]
  for epoch in range(1,EPOCHS+1):
   model.train()
   for batch,by in loader:
    opt.zero_grad();loss=(model(batch)-by).square().mean()
    if not torch.isfinite(loss):raise RuntimeError("nonfinite fit")
    loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.0);opt.step()
   model.eval()
   with torch.no_grad(): pv=torch.cat([model(a) for a in torch.from_numpy(x[va]).split(32)]).numpy()*ys+ym
   vm=float(np.mean(((pv-y[va])/sd)**2));history.append(vm)
   if vm<best:
    best=vm;best_epoch=epoch
    tmp=f.with_suffix(".tmp")
    torch.save(dict(model=model.state_dict(),mean=torch.from_numpy(mean),scale=torch.from_numpy(scale),ym=torch.from_numpy(ym),ys=torch.from_numpy(ys)),tmp)
    tmp.replace(f)
  rec=dict(name=name,width=w,fraction=frac,mode=mode,n_train=len(ids),n_validation=len(va),best_epoch=best_epoch,val_mse=best,parameters=sum(p.numel() for p in model.parameters()),sha256=sha(f),protocol=protocol,validation_history=history)
  atomic(meta,rec);recs[name]=rec
  print("fit",subject,name,best_epoch,flush=True)
 atomic(dest/f"{subject:02d}-fit.json",dict(subject=subject,baseline_sha=sha(dest/f"{subject:02d}-baseline.npz"),models=recs,protocol=protocol))
def score(subject,d,dest,lock,protocol):
 torch.set_num_threads(2);fitrec=json.loads((dest/f"{subject:02d}-fit.json").read_text())
 assert lock["protocol"]==protocol and lock["fits"][str(subject)]==sha(dest/f"{subject:02d}-fit.json")
 b=dest/f"{subject:02d}-baseline.npz";assert sha(b)==fitrec["baseline_sha"]
 B=arrays(b);te=np.flatnonzero(d["split"]==2);y=d["target"][te];mu=B["mu"];sd=B["sd"]
 # Future lead and target are not included in persistence or ridge input.
 im=imu_features(d["imu"][te]);p=np.repeat(d["imu"][te,-5:].mean(1)[:,None],3,axis=1)
 preds={"mean":np.broadcast_to(mu,y.shape),"persistence":p,
        "imu_history_ridge":(((im-B["im"])/B["istd"])@B["coef"].T+B["intercept"]).reshape(-1,3,6)*sd+mu}
 for name,w,frac,mode in GRID:
  f=dest/f"{subject:02d}-{name}.pt";assert fitrec["models"][name]["sha256"]==sha(f)
  ck=torch.load(f,weights_only=True);model=Net(w);model.load_state_dict(ck["model"]);model.eval()
  def predict(key):
   x=signal(d[key][te],mode)
   x=np.clip((x-ck["mean"].numpy())/ck["scale"].numpy(),-12,12).astype(np.float32)
   with torch.no_grad():return torch.cat([model(a) for a in torch.from_numpy(x).split(32)]).numpy()*ck["ys"].numpy()+ck["ym"].numpy()
  preds[name]=predict("eeg")
  if name=="eeg8-100":preds["eeg8-100-shift5s"]=predict("lag")
 out={k:nrm(v,y,sd,mu,p) for k,v in preds.items()}
 tr=np.flatnonzero(d["split"]==0)
 # Observed IMU near-static proxy: train-fitted low history variation and high
 # subsequent change. Future target filters analysis only, never prediction.
 motion=lambda im:np.sqrt(np.mean((im.std(1)/sd[1])**2,axis=1))
 change=lambda yt,pst:np.sqrt(np.mean(((yt-pst)/sd)**2,axis=(1,2)))
 train_p=np.repeat(d["imu"][tr,-5:].mean(1)[:,None],3,axis=1)
 low=float(np.quantile(motion(d["imu"][tr]),.20))
 large=float(np.quantile(change(d["target"][tr],train_p),.75))
 idx=(motion(d["imu"][te])<=low)&(change(y,p)>=large)
 onset=dict(n=int(idx.sum()),low_motion_train_q20=low,large_change_train_q75=large)
 if idx.sum()>=5:onset["metrics"]={k:nrm(v[idx],y[idx],sd,mu,p[idx]) for k,v in preds.items()}
 atomic(dest/f"{subject:02d}-score.json",dict(subject=subject,protocol=protocol,trial_count=len(te),metrics=out,onset_proxy=onset))
 print("score",subject,len(te),flush=True)
def main():
 import argparse
 p=argparse.ArgumentParser();p.add_argument("action",choices=("prepare","fit","lock","score"))
 p.add_argument("--root",type=P,required=True);p.add_argument("--output",type=P,required=True);p.add_argument("--protocol",type=P,required=True);p.add_argument("--subject",type=int)
 a=p.parse_args();a.output.mkdir(exist_ok=True,parents=True)
 cfg=json.loads(a.protocol.read_text());protocol=sha(a.protocol)
 assert cfg["source_sha256"]==sha(P(__file__))
 if a.action=="lock":
  assert not list(a.output.glob("*-score.json")) and not(a.output/"lock.json").exists()
  fits={}
  for s in SUBS:
   f=a.output/f"{s:02d}-fit.json";r=json.loads(f.read_text());assert r["protocol"]==protocol and len(r["models"])==len(GRID);fits[str(s)]=sha(f)
  atomic(a.output/"lock.json",dict(protocol=protocol,fits=fits));return
 for s in [a.subject] if a.subject is not None else SUBS:
  if a.action=="prepare":build(s,a.root/f"sub-{s:03d}",a.output);continue
  d=arrays(a.output/f"{s:02d}-windows.npz")
  if a.action=="fit":
   assert not(a.output/"lock.json").exists();fit(s,d,a.output,protocol)
  else:score(s,d,a.output,json.loads((a.output/"lock.json").read_text()),protocol)
if __name__=="__main__":main()
