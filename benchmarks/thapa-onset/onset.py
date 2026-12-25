#!/usr/bin/env python3
"""Same-person causal movement-onset forecasts on the actual Thapa2025 dataset."""
import argparse,hashlib,json,pathlib,re,math
import numpy as np
import pandas as pd
from scipy.signal import sosfilt,butter,sosfilt_zi
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset

P=pathlib.Path
SUBS=(1,3,4,5,6,7)
FS=250
H=(.25,.5,1.0)
TOL=.25
STRIDE=25
EPOCHS=25
MOTOR=("FC5","FC1","FC2","FC6","C3","C4","CP1","CP2")
PERI=("Fp1","Fp2","F7","F8","T7","T8","O1","O2")
EOG=("EOGU","EOGD","EOGL","EOGR")
ACC=("X","Y","Z")
LINEAR=("cue","acc","cue_acc","motor01","motor04","motorERD","peripheral04","peripheralERD","eog04","older_motor04","motor04_cue_acc")
NEURAL=("tc_motor04","tc_peripheral04")
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def atom(p,o):
 t=p.with_suffix(".tmp");t.write_text(json.dumps(o,indent=2)+"\n");t.replace(p)
def filter_(x,band):
 sos=butter(4,band,btype="bandpass" if isinstance(band,tuple) else "lowpass",fs=FS,output="sos")
 return sosfilt(sos,x,axis=0,zi=sosfilt_zi(sos)[:,:,None]*x[0])[0]
def runs(root,sub,day):
 d=root/"sourcedata"/f"sub-{sub:02d}"/f"ses-{day:02d}"/"eeg"
 return sorted(d.glob("*_eeg.eeg"))
def load_run(f,manifest):
 vh=f.with_suffix(".vhdr");ev=P(str(f).replace("_eeg.eeg","_events.tsv"))
 dig={}
 for p in (f,vh,ev):
  row=manifest[str(p)]
  b=p.read_bytes()
  chk=hashlib.sha256(b).hexdigest() if row["checksum_algorithm"]=="sha256" else hashlib.sha1(f"blob {len(b)}\0".encode()+b).hexdigest()
  assert chk==row["checksum"] and len(b)==row["size"],str(p)
  dig[p.name]=sha(p)
 h=vh.read_text(encoding="utf8",errors="replace")
 assert "SamplingInterval=4000" in h and "NumberOfChannels=39" in h and "IEEE_FLOAT_32" in h and "MULTIPLEXED" in h
 ch=h.split("[Channel Infos]")[1].split("[Coordinates]")[0]
 fields=[re.match(r"^Ch(\d+)=(.*)$",v.strip()) for v in ch.splitlines()]
 fields=[v for v in fields if v];assert len(fields)==39
 names=[v[2].split(",")[0] for v in fields];scales=[float(v[2].split(",")[2]) for v in fields]
 assert all(n in names for n in MOTOR+PERI+EOG+ACC+("TRIG",))
 raw=np.fromfile(f,dtype="<f4").reshape(-1,39).astype(np.float64)*np.array(scales)
 assert np.isfinite(raw).all()
 events=pd.read_csv(ev,sep="\t")
 cue=(events[events.trial_type=="trial_start"].onset.to_numpy()*FS).round().astype(int)
 end=(events[events.trial_type=="trial_end"].onset.to_numpy()*FS).round().astype(int)
 # Tgt annotations are an independent descriptive audit, never used to define labels or features.
 author=(events[events.trial_type.astype(str).str.startswith("Tgt")].onset.to_numpy()*FS).round().astype(int)
 assert len(cue)==len(end);assert (cue<end).all() and (end<=len(raw)).all()
 return raw,names,cue,end,author,dig
def onset_labels(acc,cue,end):
 z=np.linalg.norm(acc,axis=1)[:,None]
 # Published threshold 2000 in scaled source channel units, but implement causal
 # lowpass (never zero-phase) and three consecutive samples to suppress spikes.
 v=np.diff(filter_(z,10)[:,0],prepend=z[0,0])
 ans=[]
 for a,b in zip(cue,end):
  g=np.flatnonzero(np.convolve((v[a:b]>2000).astype(int),np.ones(3,dtype=int),mode="valid")==3)
  ans.append(int(a+g[0]) if len(g) else -1)
 return np.array(ans,dtype=int)
def lowfeat(x,t):
 a=x[t-500:t];assert len(a)==500
 return a.reshape(10,50,-1).mean(1).ravel()
def erdfeat(x,t):
 a=x[t-500:t];return np.log(np.mean(a.reshape(4,125,-1)**2,axis=1).clip(1e-5)).ravel()
def accfeat(x,t):
 a=x[t-500:t];d=np.diff(a,axis=0,prepend=a[:1])
 # Translation-insensitive dynamics and history means, prior samples only.
 return np.concatenate(((a-a[:25].mean(0)).reshape(10,50,3).mean(1).ravel(),
                        np.log1p(np.abs(d).reshape(10,50,3).mean(1)).ravel(),
                        np.log1p(np.std(a.reshape(10,50,3),axis=1)).ravel()))
def cuefeat(el):
 return np.r_[el,el**2,el**3,np.exp(-.5*((el-np.arange(0,13,.5))/.35)**2)]
def prepare(root,sub,day,manifest):
 F={m:[] for m in LINEAR+NEURAL};Y=[];T=[];G=[];O=[];audit=[];gid=0
 rr=runs(root,sub,day);assert len(rr)>=3
 for j,f in enumerate(rr):
  raw,n,a,b,author,hashes=load_run(f,manifest)
  ix=lambda channels:[n.index(c) for c in channels]
  m,p,e,ac=raw[:,ix(MOTOR)],raw[:,ix(PERI)],raw[:,ix(EOG)],raw[:,ix(ACC)]
  mo1=filter_(m,(.1,1));mo4=filter_(m,(.1,4));po4=filter_(p,(.1,4));eo4=filter_(e,(.1,4))
  merd=filter_(m,(8,30));perd=filter_(p,(8,30));aa=filter_(ac,10)
  on=onset_labels(ac,a,b);diff=[]
  total=0;pos=np.zeros(3,dtype=int);detected=0;short=0
  for k,(cue,end,o) in enumerate(zip(a,b,on)):
   gid+=1
   if o>=0:detected+=1
   candidates=author[(author>=cue)&(author<end)]
   if len(candidates)==1 and o>=0:diff.append((o-candidates[0])/FS)
   # Evaluate entire instructed waiting interval, not handpicked quiet windows.
   # Stop at measured onset; no action or future input to model. If absent, use
   # all trial waiting time to end; negative labels and false alarms retained.
   stop=int(o if o>=0 else end)
   tt=np.arange(int(cue),stop,STRIDE)
   tt=tt[tt>=1250] # 2s input + 3s older-EEG control, all from same run.
   if not len(tt):short+=1;continue
   for t in tt:
    assert t<stop and t>=500
    y=[int(o>=0 and (o-t)/FS>=h-1e-8 and (o-t)/FS<h+TOL) for h in H]
    Y.append(y);pos+=y;T.append(t);G.append(gid);O.append(o);total+=1
    cv=cuefeat((t-cue)/FS);av=accfeat(aa,t);mv=lowfeat(mo4,t)
    F["cue"].append(cv);F["acc"].append(av);F["cue_acc"].append(np.r_[cv,av])
    F["motor01"].append(lowfeat(mo1,t));F["motor04"].append(mv);F["motorERD"].append(erdfeat(merd,t))
    F["peripheral04"].append(lowfeat(po4,t));F["peripheralERD"].append(erdfeat(perd,t))
    F["eog04"].append(lowfeat(eo4,t));F["older_motor04"].append(lowfeat(mo4,t-750))
    F["motor04_cue_acc"].append(np.r_[mv,cv,av])
    F["tc_motor04"].append(mo4[t-500:t:5].T.copy());F["tc_peripheral04"].append(po4[t-500:t:5].T.copy())
  audit.append(dict(run=f.name,n_trials=len(a),n_detected=detected,n_no_candidate=short,n_candidates=total,positives=pos.tolist(),
                    source_sha256=hashes,author_offsets={"n":len(diff),"median":float(np.median(diff)) if diff else None,
                    "within_250ms":float(np.mean(np.abs(diff)<=.25)) if diff else None}))
  if day==1:
   # last complete Day1 run held validation, every earlier run for fit.
   # this preserves the natural order, all Day2 runs remain untouched.
   pass
 d={m:np.asarray(x,dtype=np.float32) for m,x in F.items()}
 yy=np.asarray(Y,dtype=np.int64);g=np.asarray(G);o=np.asarray(O);times=np.asarray(T)
 valid=np.ones(len(yy),dtype=bool)
 splits=np.concatenate([np.repeat(int(day==1 and j==len(rr)-1),r["n_candidates"]) for j,r in enumerate(audit)])
 assert len(splits)==len(yy) and np.isfinite(yy).all()
 d.update(y=yy,t=times,g=g,o=o,split=splits)
 return d,audit
class TC(nn.Module):
 def __init__(self,w=8):
  super().__init__()
  self.temporal=nn.ModuleList([nn.Conv2d(1,w,(1,k),padding=(0,k//2),bias=False) for k in (7,15,31)])
  self.spatial=nn.Sequential(nn.Conv2d(3*w,3*w,(8,1),groups=3*w,bias=False),nn.BatchNorm2d(3*w),nn.ELU(),nn.AvgPool2d((1,5)),nn.Dropout(.15),nn.Conv2d(3*w,w,1))
  self.pos=nn.Parameter(torch.zeros(1,20,w))
  self.att=nn.TransformerEncoderLayer(w,2,dim_feedforward=2*w,dropout=.15,batch_first=True,norm_first=True)
  self.tcn=nn.Sequential(nn.Conv1d(w,w,5,padding=2),nn.ELU(),nn.Conv1d(w,w,3,padding=2,dilation=2),nn.ELU())
  self.out=nn.Linear(2*w,3)
 def forward(self,x):
  z=torch.cat([f(x[:,None]) for f in self.temporal],1)
  z=self.spatial(z).squeeze(2).transpose(1,2);z=self.att(z+self.pos);z=self.tcn(z.transpose(1,2))
  return self.out(torch.cat((z.mean(-1),z[:,:,-1]),1))
def event_metrics(score,y,t,g,o,threshold,h,all_detected):
 # one-second refractory between alerts, applied within trial; measure first hit.
 hits=set();false=0;leads=[]
 for k in np.unique(g):
  idx=np.flatnonzero(g==k);nextt=-1
  for i in idx:
   if t[i]<nextt or score[i]<threshold:continue
   nextt=t[i]+FS
   if y[i] and k not in hits:
    hits.add(k);leads.append((o[i]-t[i])/FS)
   else:false+=1
 mins=len(y)*STRIDE/FS/60
 return dict(sensitivity=len(hits)/max(1,all_detected),hits=len(hits),all_detected=all_detected,false_alarms=false,
             waiting_minutes=mins,false_alarms_per_min=false/max(mins,1e-12),median_lead=float(np.median(leads)) if leads else None)
def choose(score,d,inds,k,audit):
 y=d["y"][inds,k];t=d["t"][inds];g=d["g"][inds];o=d["o"][inds]
 all_detected=audit[-1]["n_detected"]
 # Fixed grid including no-alert; maximize sensitivity with <=1 false/min.
 options=np.r_[np.linspace(0,1,201),1.01]
 rows=[event_metrics(score,y,t,g,o,float(th),H[k],all_detected) for th in options]
 valid=[(r["sensitivity"],-r["false_alarms_per_min"],float(th)) for r,th in zip(rows,options) if r["false_alarms_per_min"]<=1]
 return max(valid)[2]
def fit(sub,d,audit,out,protocol):
 torch.set_num_threads(2);tr=np.flatnonzero(d["split"]==0);va=np.flatnonzero(d["split"]==1)
 y=d["y"];assert min(y[tr].sum(0))>0 and min(y[va].sum(0))>0
 rec={}
 for name in LINEAR:
  x=d[name];mu=x[tr].mean(0);sd=x[tr].std(0).clip(1e-5);z=np.clip((x-mu)/sd,-10,10)
  scalers=[];pv=[]
  for k in range(3):
   m=LogisticRegression(C=.1,class_weight="balanced",max_iter=1000,random_state=0).fit(z[tr],y[tr,k])
   scalers.append((m.coef_[0],m.intercept_[0]));pv.append(m.predict_proba(z[va])[:,1])
  p=out/f"{sub:02d}-{name}.npz"
  np.savez(p,mu=mu,sd=sd,coef=np.stack([a for a,b in scalers]),intercept=np.asarray([b for a,b in scalers]))
  th=[choose(pv[k],d,va,k,audit) for k in range(3)]
  rec[name]=dict(sha256=sha(p),threshold=th,val_ap=[float(average_precision_score(y[va,k],pv[k])) for k in range(3)])
 for name in NEURAL:
  torch.manual_seed(0);x=d[name];mu=x[tr].mean((0,2),keepdims=True);sd=x[tr].std((0,2),keepdims=True).clip(1e-5)
  z=np.clip((x-mu)/sd,-10,10).astype(np.float32);model=TC();opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
  pw=(len(tr)-y[tr].sum(0))/y[tr].sum(0)
  lossfn=nn.BCEWithLogitsLoss(pos_weight=torch.as_tensor(pw,dtype=torch.float32))
  gen=torch.Generator().manual_seed(0)
  dl=DataLoader(TensorDataset(torch.from_numpy(z[tr]),torch.as_tensor(y[tr],dtype=torch.float32)),batch_size=64,shuffle=True,generator=gen)
  best=-1;hist=[];p=out/f"{sub:02d}-{name}.pt"
  for ep in range(1,EPOCHS+1):
   model.train()
   for xb,yb in dl:
    opt.zero_grad();loss=lossfn(model(xb),yb);assert torch.isfinite(loss)
    loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step()
   model.eval()
   with torch.no_grad():v=torch.cat([model(xb).sigmoid() for xb in torch.from_numpy(z[va]).split(128)]).numpy()
   ap=[float(average_precision_score(y[va,k],v[:,k])) for k in range(3)];hist.append(ap)
   if np.mean(ap)>best:
    best=float(np.mean(ap));best_ap=ap;best_ep=ep;pv=v.copy()
    tmp=p.with_suffix(".tmp");torch.save({"model":model.state_dict(),"mu":torch.from_numpy(mu),"sd":torch.from_numpy(sd)},tmp);tmp.replace(p)
  th=[choose(pv[:,k],d,va,k,audit) for k in range(3)]
  rec[name]=dict(sha256=sha(p),threshold=th,val_ap=best_ap,best_epoch=best_ep,history=hist,parameters=sum(x.numel() for x in model.parameters()))
 atom(out/f"{sub:02d}-fit.json",dict(subject=sub,protocol=protocol,train_runs=audit[:-1],validation_run=audit[-1],models=rec))
 print("fit",sub,len(tr),len(va),flush=True)
def evaluate(sub,d,audit,out,protocol,lock):
 fitrec=out/f"{sub:02d}-fit.json";r=json.loads(fitrec.read_text());assert lock["fits"][str(sub)]==sha(fitrec) and r["protocol"]==protocol
 # No train/test source file overlaps.
 a={h for run in r["train_runs"]+[r["validation_run"]] for h in run["source_sha256"].values()}
 b={h for run in audit for h in run["source_sha256"].values()};assert not a&b
 y=d["y"];pred={}
 for name in LINEAR:
  f=out/f"{sub:02d}-{name}.npz";assert sha(f)==r["models"][name]["sha256"];q=np.load(f,allow_pickle=False)
  z=np.clip((d[name]-q["mu"])/q["sd"],-10,10);pred[name]=expit(z@q["coef"].T+q["intercept"])
 for name in NEURAL:
  f=out/f"{sub:02d}-{name}.pt";assert sha(f)==r["models"][name]["sha256"];q=torch.load(f,weights_only=True)
  model=TC();model.load_state_dict(q["model"]);model.eval();torch.set_num_threads(2)
  x=np.clip((d[name]-q["mu"].numpy())/q["sd"].numpy(),-10,10).astype(np.float32)
  with torch.no_grad():pred[name]=torch.cat([model(z).sigmoid() for z in torch.from_numpy(x).split(128)]).numpy()
 n=sum(run["n_detected"] for run in audit)
 metrics={}
 for name,p in pred.items():
  rows=[]
  for k,h in enumerate(H):
   th=r["models"][name]["threshold"][k]
   m=event_metrics(p[:,k],y[:,k],d["t"],d["g"],d["o"],th,h,n)
   m.update(ap=float(average_precision_score(y[:,k],p[:,k])),prevalence=float(y[:,k].mean()),threshold=th)
   rows.append(m)
  metrics[name]=rows
 atom(out/f"{sub:02d}-score.json",dict(subject=sub,protocol=protocol,test_runs=audit,metrics=metrics))
 print("score",sub,len(y),n,flush=True)
def main():
 p=argparse.ArgumentParser();p.add_argument("action",choices=("fit","lock","score"))
 for k in ("root","output","protocol"):p.add_argument("--"+k,type=P,required=True)
 p.add_argument("--subject",type=int,choices=SUBS)
 a=p.parse_args();a.output.mkdir(exist_ok=True,parents=True);cfg=json.loads(a.protocol.read_text());pr=sha(a.protocol)
 assert cfg["source_sha256"]==sha(P(__file__))
 manifest={x["path"]:x for x in json.loads((a.root/"manifest.json").read_text())};assert cfg["manifest_sha256"]==sha(a.root/"manifest.json")
 if a.action=="lock":
  assert not(a.output/"lock.json").exists() and not list(a.output.glob("*-score.json"))
  fits={}
  for s in SUBS:
   f=a.output/f"{s:02d}-fit.json";r=json.loads(f.read_text());assert r["protocol"]==pr and set(r["models"])==set(LINEAR+NEURAL)
   for m,v in r["models"].items():assert sha(a.output/f"{s:02d}-{m}.{('pt' if m in NEURAL else 'npz')}")==v["sha256"]
   fits[str(s)]=sha(f)
  atom(a.output/"lock.json",dict(protocol=pr,fits=fits));return
 for s in [a.subject] if a.subject else SUBS:
  f=a.output/f"{s:02d}-{a.action}.json"
  if f.exists():continue
  if a.action=="fit":
   assert not(a.output/"lock.json").exists()
   d,audit=prepare(a.root,s,1,manifest);fit(s,d,audit,a.output,pr)
  else:
   lock=json.loads((a.output/"lock.json").read_text());assert lock["protocol"]==pr
   d,audit=prepare(a.root,s,2,manifest);evaluate(s,d,audit,a.output,pr,lock)
if __name__=="__main__":main()
