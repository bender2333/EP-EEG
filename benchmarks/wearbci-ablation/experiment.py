import argparse, pathlib, hashlib, json, math, sys, types, subprocess, time, pickle
import numpy as np,pandas as pd
from sklearn.metrics import balanced_accuracy_score, accuracy_score, f1_score,confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
P=pathlib.Path; ROOT=P('data'); OUT=P('out');OUT.mkdir(exist_ok=True)
CL=['shaking_head','nodding','eye_movement','stretching_arm','tapping']
COLS=['Fp1','Fp2','F7','F8','T3','T4','O1','O2'];AX=['acc_x','acc_y','acc_z','gyro_x','gyro_y','gyro_z']
PL=['head','left_wrist','right_wrist']; SEEDS=[0,1,2]
CFG=dict(F1=32,temp_kernel_lengths=[20,32,64],d_group=16,D=2,pool_length_1=8,pool_length_2=7,dropout_conv=.4,use_group_attn=True,q_heads=4,kv_heads=2,trans_depth=5,trans_dropout=.4,tcn_depth=2,kernel_length_tcn=4,dropout_tcn=.3)
AUTHOR='701a361640708ef1cc07cf22660d47edc6d9bf3c'
def sha(p):return hashlib.sha256(P(p).read_bytes()).hexdigest()
def dump(p,x):
 p=P(p);q=p.with_suffix('.tmp');q.write_text(json.dumps(x,indent=2,allow_nan=False));q.replace(p)
def read(p,cols):
 a=pd.read_csv(p);t=pd.to_datetime(a.iloc[:,0],format='mixed').astype('int64').to_numpy()/1e9;x=a[cols].to_numpy(np.float32)
 d=np.diff(t);audit={'rows':len(t),'reversals':int((d<0).sum()),'duplicates':int((d==0).sum()),'max_reversal_ms':float(max(0,-d.min())*1000) if len(d) else 0.,'p99_interval_ms':float(np.quantile(d[d>0],.99)*1000) if (d>0).any() else None,'sha256':sha(p)}
 good=np.isfinite(x).all(1);t=t[good];x=x[good];idx=np.argsort(t,kind='stable');t=t[idx];x=x[idx];k=np.r_[t[:-1]!=t[1:],True] if len(t) else np.zeros(0,bool)
 return t[k],x[k],audit
def source(s,c):
 b=ROOT/f'sub-{s:03}';r=P('body_movement')/f'body_movement_{CL[c]}.csv';return b/'eeg'/r,[b/'imu'/p/r for p in PL]
def windows(s,c,extract):
 e,pp=source(s,c); rec={'subject':s,'label':c,'raw_label':CL[c],'label_basis':'paper section 4.2 plus exact filenames; tapping is only unmatched fifth paper action typing (inferred)','eeg':str(e),'imu':[str(p) for p in pp],'intervals':[[12,18],[32,38],[52,58]],'rejected':{},'eligible':0,'paired':0}
 def rej(k):rec['rejected'][k]=rec['rejected'].get(k,0)+1
 if not e.exists() or e.stat().st_size<1000:rej('missing EEG');return rec,[]
 t,x,au=read(e,COLS);rec['eeg_audit']=au
 if len(t)<500:rej('insufficient EEG record');return rec,[]
 t0=t[0];rec['start_epoch']=float(t0);rec['end_epoch']=float(t[-1]);rec['duration_s']=float(t[-1]-t0)
 if not 68<=t[-1]-t0<=72:rej('record not 70 seconds');return rec,[]
 imu=[];audit=[];gyro=[]
 for p in pp:
  if not p.exists() or p.stat().st_size<1000:imu.append(None);audit.append(None);gyro.append(None);continue
  a,v,b=read(p,AX);imu.append((a,v));audit.append(b)
  # audit same protocol phases; no threshold for labels
  gyro.append([float(np.sqrt(np.mean(v[(a>=t0+10*j)&(a<t0+10*(j+1)),3:]**2))) if ((a>=t0+10*j)&(a<t0+10*(j+1))).sum()>10 else None for j in range(7)])
 rec['imu_audit']=audit;rec['gyro_10s_rms']=gyro
 rows=[]
 for start in [12,14,16,32,34,36,52,54,56]:
  a=t0+start;b=a+2;g=a+np.arange(500)/250; i=np.searchsorted(t,g,'left');i=np.clip(i,1,len(t)-1);i=np.where(abs(t[i]-g)<abs(t[i-1]-g),i,i-1)
  if t[i].min()<a or t[i].max()>=b:
   # choose nearest actual observation strictly within the same 2s support
   lo=np.searchsorted(t,a,'left');hi=np.searchsorted(t,b,'left');i=np.clip(i,lo,hi-1)
  if i.min()<0 or i.max()>=len(t) or max(abs(t[i]-g))>.02 or len(np.unique(i))<450:
   rej('EEG gap/staleness or fewer than 450 distinct samples');continue
  z=x[i].T;z=z-z.mean(1,keepdims=True);feats=[]
  for pl,u in zip(PL,imu):
   if u is None:rej(pl+' missing IMU');feats=None;break
   it,iv=u;lo=np.searchsorted(it,a,'left');hi=np.searchsorted(it,b,'left')
   if hi-lo<30 or np.max(np.diff(np.r_[a,it[lo:hi],b]))>.15:rej(pl+' gap or insufficient IMU');feats=None;break
   v=iv[lo:hi];feats.extend(np.concatenate([v.mean(0),v.std(0),np.sqrt((v*v).mean(0))]))
  rec['eligible']+=1
  if feats is not None:rec['paired']+=1
  if extract:rows.append((z,np.full(54,np.nan,np.float32) if feats is None else np.array(feats,np.float32),c,s,start))
 return rec,rows
def audit():
 # eligibility audit without cutting windows; determine candidates by file metadata and length only
 subjects=[]
 for s in range(1,37):
  if all(source(s,c)[0].exists() and source(s,c)[0].stat().st_size>1000 for c in range(5)):subjects.append(s)
 assert len(subjects)>10
 arr=np.random.default_rng(42).permutation(sorted(subjects)).tolist();n=round(.6*len(arr));m=round(.2*len(arr));split={'train':arr[:n],'val':arr[n:n+m],'test':arr[n+m:]}
 dump(OUT/'split.json',split)
 recs=[]
 for group,ss in split.items():
  rows=[]
  for s in ss:
   for c in range(5):
    r,q=windows(s,c,True);r['split']=group;recs.append(r);rows+=q
  z,im,y,s,t=zip(*rows); np.savez_compressed(OUT/(group+'.npz'),x=np.stack(z),imu=np.stack(im),y=y,s=s,t=t)
  assert set(y)==set(range(5))
  print(group,len(rows),sum(np.isfinite(im).all(1)),flush=True)
 dump(OUT/'manifest.json',recs)
def model(k):
 # load the author's model package without executing unrelated model registry imports
 if 'models' not in sys.modules:
  a=types.ModuleType('models');a.__path__=[str(P('author/models').resolve())];sys.modules['models']=a
 sys.path.insert(0,str(P('author').resolve()))
 from models.tcformer import TCFormerModule
 assert subprocess.check_output(['git','-C','author','rev-parse','HEAD'],text=True).strip()==AUTHOR
 return TCFormerModule(n_channels=8,n_classes=k,**CFG)
def load(group,k):
 a=np.load(OUT/(group+'.npz'));x,im,y,s,t=[a[p] for p in ('x','imu','y','s','t')]
 g=y>=3 if k==2 else np.ones(len(y),bool);return x[g],im[g],(y[g]-3 if k==2 else y[g]),s[g],t[g]
def macro(y,p,s,k):
 o={}
 for n in np.unique(s):
  i=s==n; yy=y[i];pp=p[i];cm=confusion_matrix(yy,pp,labels=range(k));counts=cm.sum(1);v=counts>0
  o[str(n)]={'n':int(i.sum()),'classes':int(v.sum()),'balanced':float((cm.diagonal()[v]/counts[v]).mean()),'accuracy':float(accuracy_score(yy,pp)),'f1':float(f1_score(yy,pp,labels=np.flatnonzero(v),average='macro',zero_division=0)),'cm':cm.tolist()}
 good=[v for v in o.values() if v['classes']==k]
 return {'participants':o,'n_complete':len(good),'balanced':float(np.mean([z['balanced'] for z in good])) if good else None,'accuracy':float(accuracy_score(y,p)) if len(y) else None,'macro_f1':float(np.mean([z['f1'] for z in good])) if good else None,'cm':confusion_matrix(y,p,labels=range(k)).tolist()}
def prep(k):
 x,i,y,s,t=load('train',k);v,j,w,vs,vt=load('val',k)
 mu=x.mean((0,2),keepdims=True);sd=np.maximum(x.std((0,2),keepdims=True),1e-6)
 return (x-mu)/sd,y,s,(v-mu)/sd,w,vs,mu,sd
def pred(m,x):
 m.eval()
 with torch.no_grad():return torch.cat([m(torch.as_tensor(q,dtype=torch.float32)) for q in np.array_split(x,max(1,math.ceil(len(x)/32)))]).argmax(1).numpy()
def fit(k,seed,smoke=False):
 x,y,s,v,w,vs,mu,sd=prep(k); torch.manual_seed(seed);np.random.seed(seed);m=model(k)
 opt=torch.optim.AdamW(m.parameters(),lr=.001);wt=len(y)/(np.bincount(y,minlength=k)*k);loss=nn.CrossEntropyLoss(weight=torch.tensor(wt,dtype=torch.float32))
 xt=torch.tensor(x);yt=torch.tensor(y);d=OUT/f'{k}-{seed}.pt';rec=OUT/f'{k}-{seed}.json'
 if smoke:
  z=m(xt[:4]);assert z.shape==(4,k);loss(z,yt[:4]).backward();print('real smoke',k,z.shape,sum(p.numel() for p in m.parameters()),flush=True);return
 if d.exists() and rec.exists() and json.loads(rec.read_text()).get('sha')==sha(d):return
 ck=OUT/f'{k}-{seed}.resume.pt';best=-1;bad=0;history=[];start=0
 if ck.exists():
  a=torch.load(ck,weights_only=False);m.load_state_dict(a['model']);opt.load_state_dict(a['opt']);torch.set_rng_state(a['rng']);best=a['best'];bad=a['bad'];history=a['history'];start=a['epoch'];state=a['state']
 for ep in range(start,50):
  m.train()
  for ix in torch.randperm(len(xt)).split(32):
   opt.zero_grad();l=loss(m(xt[ix]),yt[ix]);l.backward();opt.step()
  z=macro(w,pred(m,v),vs,k)['balanced'];history.append(z)
  if z>best:best=z;bad=0;state={a:b.detach().clone() for a,b in m.state_dict().items()}
  else:bad+=1
  t=ck.with_suffix('.tmp');torch.save({'model':m.state_dict(),'opt':opt.state_dict(),'rng':torch.get_rng_state(),'history':history,'best':best,'bad':bad,'epoch':ep+1,'state':state},t);t.replace(ck)
  print(k,seed,ep+1,z,flush=True)
  if bad>=10:break
 t=d.with_suffix('.tmp');torch.save(state,t);t.replace(d);dump(rec,{'seed':seed,'classes':k,'best_val':best,'best_epoch':int(np.argmax(history)+1),'history':history,'sha':sha(d),'parameters':sum(p.numel() for p in m.parameters())})
def simple(x):
 return np.concatenate([x.std(-1),np.sqrt((np.diff(x,axis=-1)**2).mean(-1))],1)
def logistic(x,y):
 a=StandardScaler().fit(x);m=LogisticRegression(C=1,class_weight='balanced',max_iter=2000,random_state=0).fit(a.transform(x),y);return a,m
def fit_logistic(k):
 x,i,y,s,t=load('train',k); mask=np.isfinite(i).all(1)
 f=OUT/f'logistic-{k}.pkl'; q=f.with_suffix('.tmp');q.write_bytes(pickle.dumps({'simple':logistic(simple(x),y),'imu':logistic(i[mask],y[mask])}));q.replace(f)
def score(k):
 x,i,y,s,t=load('train',k);q,j,z,ss,tt=load('test',k);mu=x.mean((0,2),keepdims=True);sd=np.maximum(x.std((0,2),keepdims=True),1e-6)
 xmask=np.isfinite(i).all(1);qmask=np.isfinite(j).all(1);lm=pickle.loads((OUT/f'logistic-{k}.pkl').read_bytes());a,b=lm['simple'];p=b.predict(a.transform(simple(q)));out={'full':{'simple':macro(z,p,ss,k)},'paired':{'simple':macro(z[qmask],p[qmask],ss[qmask],k)}}
 a,b=lm['imu'];p=b.predict(a.transform(j[qmask]));out['paired']['imu']=macro(z[qmask],p,ss[qmask],k)
 for seed in SEEDS:
  m=model(k);f=OUT/f'{k}-{seed}.pt';r=json.loads((OUT/f'{k}-{seed}.json').read_text());assert r['sha']==sha(f)
  m.load_state_dict(torch.load(f,weights_only=True));p=pred(m,(q-mu)/sd);out['full'][str(seed)]=macro(z,p,ss,k);out['paired'][str(seed)]=macro(z[qmask],p[qmask],ss[qmask],k)
 dump(OUT/f'score-{k}.json',out)
def main():
 torch.set_num_threads(3)
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['audit','smoke','fit','lock','score']);a=p.parse_args()
 if a.stage=='audit':audit()
 elif a.stage=='smoke':
  for k in [5,2]:fit(k,0,True)
 elif a.stage=='fit':
  for k in [5,2]:
   for seed in SEEDS:fit(k,seed)
   fit_logistic(k)
 elif a.stage=='lock':
  files=['split.json','manifest.json','train.npz','val.npz','test.npz','logistic-5.pkl','logistic-2.pkl']+[f'{k}-{s}.{ext}' for k in [5,2] for s in SEEDS for ext in ['pt','json']]
  dump(OUT/'LOCK.json',{'source':sha(__file__),'author':AUTHOR,'config':CFG,'files':{f:sha(OUT/f) for f in files}})
 else:
  lock=json.loads((OUT/'LOCK.json').read_text());assert lock['source']==sha(__file__);assert all(sha(OUT/f)==v for f,v in lock['files'].items())
  for k in [5,2]:score(k)
if __name__=='__main__':main()

