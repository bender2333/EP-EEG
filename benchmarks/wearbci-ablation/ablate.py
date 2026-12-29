import argparse, json, hashlib, subprocess, os, sys, math
from pathlib import Path
import numpy as np, torch
from torch import nn
from scipy.signal import butter,sosfiltfilt
import experiment as base
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
OUT=Path('out')
ARMS=['raw','no_fp','fp_only','band_1_8','band_8_30','band_30_45','bp_1_45','bp_car_clip']
CANDIDATES=['raw','bp_1_45','bp_car_clip']
SEEDS=[0,1,2]
def dump(p,x):base.dump(p,x)
def filt(x,l,h):
 return sosfiltfilt(butter(4,[l,h],btype='bandpass',fs=250,output='sos'),x,axis=-1).astype(np.float32)
def transform(x,arm,stat=None):
 if arm in ['band_1_8','band_8_30','band_30_45','bp_1_45','bp_car_clip']:
  l,h={'band_1_8':(1,8),'band_8_30':(8,30),'band_30_45':(30,45),'bp_1_45':(1,45),'bp_car_clip':(1,45)}[arm];x=filt(x,l,h)
  x=x-x.mean(-1,keepdims=True)
 if arm=='bp_car_clip':
  x=x-x.mean(1,keepdims=True)
  if stat is None:
   med=np.median(x,axis=(0,2),keepdims=True);mad=np.median(np.abs(x-med),axis=(0,2),keepdims=True);limit=np.maximum(6*1.4826*mad,1e-6)
  else:med,limit,_,_=stat
  x=np.clip(x,med-limit,med+limit); x=x-x.mean(-1,keepdims=True)
 else:med=limit=None
 if stat is None:mu=x.mean((0,2),keepdims=True);sd=np.maximum(x.std((0,2),keepdims=True),1e-6)
 else:_,_,mu,sd=stat
 z=(x-mu)/sd
 if arm=='no_fp':z[:,0:2,:]=0
 if arm=='fp_only':z[:,2:,:]=0
 return z.astype(np.float32),(med,limit,mu,sd)
def data(k,arm):
 x,i,y,s,t=base.load('train',k);v,j,w,vs,vt=base.load('val',k);x,st=transform(x,arm);v,_=transform(v,arm,st)
 return x,y,s,v,w,vs,st
def fit_one(job):
 k,arm,seed=job
 torch.set_num_threads(2)
 x,y,s,v,w,vs,st=data(k,arm); torch.manual_seed(seed);np.random.seed(seed);m=base.model(k)
 opt=torch.optim.AdamW(m.parameters(),lr=.001);wt=len(y)/(np.bincount(y,minlength=k)*k);loss=nn.CrossEntropyLoss(weight=torch.tensor(wt,dtype=torch.float32))
 xt=torch.tensor(x);yt=torch.tensor(y);stem=f'{k}-{arm}-{seed}';d=OUT/(stem+'.pt');rec=OUT/(stem+'.json')
 if d.exists() and rec.exists() and json.loads(rec.read_text()).get('sha')==base.sha(d):return stem
 ck=OUT/(stem+'.resume.pt');best=-1;bad=0;history=[];start=0
 if ck.exists():
  a=torch.load(ck,weights_only=False);m.load_state_dict(a['model']);opt.load_state_dict(a['opt']);torch.set_rng_state(a['rng']);best=a['best'];bad=a['bad'];history=a['history'];start=a['epoch'];state=a['state']
 for ep in range(start,50):
  m.train()
  for ix in torch.randperm(len(xt)).split(32):
   opt.zero_grad();l=loss(m(xt[ix]),yt[ix]);l.backward();opt.step()
  z=base.macro(w,base.pred(m,v),vs,k)['balanced'];history.append(z)
  if z>best:best=z;bad=0;state={a:b.detach().clone() for a,b in m.state_dict().items()}
  else:bad+=1
  t=ck.with_suffix('.tmp');torch.save({'model':m.state_dict(),'opt':opt.state_dict(),'rng':torch.get_rng_state(),'history':history,'best':best,'bad':bad,'epoch':ep+1,'state':state},t);t.replace(ck)
  print(stem,ep+1,z,flush=True)
  if bad>=10:break
 t=d.with_suffix('.tmp');torch.save(state,t);t.replace(d);dump(rec,{'seed':seed,'classes':k,'arm':arm,'best_val':best,'best_epoch':int(np.argmax(history)+1),'history':history,'sha':base.sha(d),'parameters':sum(p.numel() for p in m.parameters())})
 return stem
def selected():
 vals={a:float(np.mean([json.loads((OUT/f'5-{a}-{s}.json').read_text())['best_val'] for s in SEEDS])) for a in CANDIDATES}
 arm=max(CANDIDATES,key=lambda a:vals[a])
 return {'candidates':vals,'selected':arm,'rule':'highest mean of three best validation participant-balanced accuracies, tie first (raw precedence)'}
def binary_arms():
 return list(dict.fromkeys(['raw',json.loads((OUT/'SELECTION.json').read_text())['selected']]))
def lock():
 files=['split.json','manifest.json','train.npz','val.npz','test.npz','SOURCE-VERIFIED.json','SELECTION.json']
 files+=[f'{k}-{a}-{s}.{ext}' for k,arms in [(5,ARMS),(2,binary_arms())] for a in arms for s in SEEDS for ext in ['pt','json']]
 dump(OUT/'LOCK.json',{'source':base.sha(__file__),'extractor':base.sha(base.__file__),'author':base.AUTHOR,'cfg':base.CFG,'files':{f:base.sha(OUT/f) for f in files},'selection':selected()})
def score():
 lock=json.loads((OUT/'LOCK.json').read_text());assert lock['source']==base.sha(__file__);assert all(base.sha(OUT/f)==h for f,h in lock['files'].items())
 result={}
 for k,arms in [(5,ARMS),(2,binary_arms())]:
  q,j,z,ss,tt=base.load('test',k);o={}
  for arm in arms:
   x,y,s,v,w,vs,st=data(k,arm);p,_=transform(q,arm,st);rows={}
   for seed in SEEDS:
    f=OUT/f'{k}-{arm}-{seed}.pt';r=json.loads((OUT/f'{k}-{arm}-{seed}.json').read_text());assert r['sha']==base.sha(f)
    m=base.model(k);m.load_state_dict(torch.load(f,weights_only=True));pr=base.pred(m,p);rows[str(seed)]=base.macro(z,pr,ss,k)
   o[arm]=rows
  result[str(k)]=o
 dump(OUT/'scores.json',result)
def main():
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['smoke','fit5','select','fit2','lock','score']);a=p.parse_args()
 torch.set_num_threads(2)
 if a.stage=='smoke':
  for arm in ARMS:
   x,y,*_=data(5,arm);m=base.model(5);z=m(torch.tensor(x[:4]));assert z.shape==(4,5) and torch.isfinite(z).all();nn.CrossEntropyLoss()(z,torch.tensor(y[:4])).backward();print(arm,z.shape,flush=True)
 elif a.stage=='select':dump(OUT/'SELECTION.json',selected())
 elif a.stage=='lock':lock()
 elif a.stage=='score':score()
 else:
  jobs=[(5,arm,s) for arm in ARMS for s in SEEDS] if a.stage=='fit5' else [(2,arm,s) for arm in binary_arms() for s in SEEDS]
  with ProcessPoolExecutor(max_workers=2,mp_context=get_context('spawn')) as ex:
   for p in ex.map(fit_one,jobs):print('DONE',p,flush=True)
if __name__=='__main__':main()
