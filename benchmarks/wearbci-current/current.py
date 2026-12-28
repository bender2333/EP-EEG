import argparse, json, hashlib, pickle, os, math
from pathlib import Path
import numpy as np, pandas as pd
from scipy.signal import butter,sosfilt
from sklearn.linear_model import Ridge
import torch
from torch import nn
torch.set_num_threads(2)
ROOT=Path('data'); OUT=Path('out'); OUT.mkdir(exist_ok=True)
SUBS=list(range(9,17)); PL=['head','left_wrist','right_wrist','left_ankle','right_ankle']
CHANNELS=['Fp1','Fp2','F7','F8','T3','T4','O1','O2']; AX=['acc_x','acc_y','acc_z','gyro_x','gyro_y','gyro_z']
ARMS=['tc_raw','tc_low','tc_band','tc_first','tc_last','tc_shuffle']
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,obj):
 p=Path(p); q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(obj,allow_nan=False,indent=2));q.replace(p)
def save(p,obj):
 q=p.with_suffix('.tmp');q.write_bytes(pickle.dumps(obj));q.replace(p)
def read(p):
 d=pd.read_csv(p); ts=pd.to_datetime(d.iloc[:,0],format='mixed').astype('int64').to_numpy()/1e9
 cols=CHANNELS if d.columns[0]=='timestamp' else AX
 v=d[cols].to_numpy(dtype=np.float32); dt=np.diff(ts)
 audit={'n':len(ts),'reversals':int((dt<0).sum()),'max_reversal_ms':float(max(0,-dt.min())*1000) if len(dt) else 0,'duplicates':int((dt==0).sum()),'p99_positive_interval_ms':float(np.quantile(dt[dt>0],.99)*1000) if (dt>0).any() else None}
 good=np.isfinite(v).all(1);ts=ts[good];v=v[good]
 o=np.argsort(ts,kind='stable');ts=ts[o];v=v[o]; keep=np.r_[ts[:-1]!=ts[1:],True] if len(ts) else np.zeros(0,bool)
 return ts[keep],v[keep],audit
def meanat(t,a,v):
 i=np.searchsorted(a,t-.25,'right');j=np.searchsorted(a,t,'right')
 if j-i<3:return None
 z=a[i:j]; gaps=np.diff(np.r_[t-.25,z,t]); 
 if max(gaps)>.15:return None
 return v[i:j].mean(0)
def prepare(s,pl,splits):
 base=ROOT/f'sub-{s:03}'; rows={k:[] for k in splits}; audit=[]; missing=[]
 for e in sorted((base/'eeg').rglob('*.csv')):
  rel=e.relative_to(base/'eeg'); a=base/'imu'/pl/rel
  if not a.exists() or a.stat().st_size<1000:missing.append(str(rel));continue
  et,ev,ea=read(e);at,av,aa=read(a)
  if len(et)<250 or len(at)<3:missing.append(str(rel));continue
  lo=max(et[0],at[0]);hi=min(et[-1],at[-1]); b=lo+.6*(hi-lo);c=lo+.8*(hi-lo)
  limits={'train':(lo,b-2),'val':(b+2,c-2),'test':(c+2,hi)}
  hp=base/'imu'/'head'/rel; ht=hv=None
  if pl!='head' and hp.exists() and hp.stat().st_size>=1000:ht,hv,_=read(hp)
  counts={}
  for k in splits:
   start,end=limits[k];n=0
   for t in np.arange(math.ceil((start+2)*2)/2,end+.00001,.5):
    grid=t-np.arange(249,-1,-1)/125; idx=np.searchsorted(et,grid,'right')-1
    if idx.min()<0:continue
    age=grid-et[idx]
    if age.max()>.15 or (age>.08).mean()>.1 or et[idx].min()<start:continue
    y=meanat(t,at,av)
    if y is None:continue
    h=meanat(t,ht,hv) if ht is not None else None
    if h is None:h=np.full(6,np.nan,dtype=np.float32)
    x=ev[idx].T; x=x-x.mean(-1,keepdims=True)
    rows[k].append((x,y,str(rel),h));n+=1
   counts[k]=n
  audit.append({'record':str(rel),'EEG':ea,'IMU':aa,'overlap_s':float(hi-lo),'counts':counts,'source':{'eeg':sha(e),'imu':sha(a),**({'head':sha(hp)} if ht is not None else {})}})
 def stack(r):
  if not r:return (np.empty((0,8,250),np.float32),np.empty((0,6),np.float32),np.array([],str),np.empty((0,6),np.float32))
  return np.stack([z[0] for z in r]),np.stack([z[1] for z in r]),np.array([z[2] for z in r]),np.stack([z[3] for z in r])
 return {k:stack(v) for k,v in rows.items()},{'records':audit,'missing':missing}
def variant(x,arm):
 if arm=='tc_low':return sosfilt(butter(3,[.5,4],btype='bandpass',fs=125,output='sos'),x,axis=-1).astype(np.float32)
 if arm=='tc_band':return sosfilt(butter(3,[8,30],btype='bandpass',fs=125,output='sos'),x,axis=-1).astype(np.float32)
 if arm=='tc_first':return x[:,:4]
 if arm=='tc_last':return x[:,4:]
 return x
class TC(nn.Module):
 def __init__(self,c):
  super().__init__()
  self.branches=nn.ModuleList([nn.Conv1d(c,8,k,padding=k//2) for k in (7,15,31)])
  self.mix=nn.Sequential(nn.Conv1d(24,16,1),nn.BatchNorm1d(16),nn.GELU(),nn.AvgPool1d(10))
  self.attn=nn.MultiheadAttention(16,2,batch_first=True,dropout=.1)
  self.temporal=nn.Sequential(nn.Conv1d(16,16,5,padding=2),nn.GELU(),nn.AdaptiveAvgPool1d(5))
  self.head=nn.Linear(80,6)
 def forward(self,x):
  z=self.mix(torch.cat([b(x) for b in self.branches],1));q=z.transpose(1,2);u,_=self.attn(q,q,q,need_weights=False)
  return self.head(self.temporal((q+u).transpose(1,2)).flatten(1))
def scale(x):
 return np.maximum(x.std((0,2),keepdims=True),1e-6)
def feats(x):
 bands=[variant(x,'tc_low'),variant(x,'tc_band')]
 return np.concatenate([x.reshape(len(x),-1),*[f for a in [x,*bands] for f in (np.abs(a).mean(-1),np.sqrt((a*a).mean(-1)))]],1)
def ridge(a,b,y,v):
 mu=a.mean(0);sd=np.maximum(a.std(0),1e-6);a=(a-mu)/sd;b=(b-mu)/sd
 opts=[]
 for alpha in [1,10,100,1000]:
  m=Ridge(alpha=alpha).fit(a,y); opts.append((float(((m.predict(b)-v)**2).mean()),alpha,m))
 loss,alpha,m=min(opts,key=lambda z:z[0]);return (m,mu,sd),{'alpha':alpha,'val_mse':loss}
def rp(m,x):return m[0].predict((x-m[1])/m[2])
def neural(x,v,y,w,ids,arm):
 x=variant(x,arm);v=variant(v,arm); sd=scale(x);x=x/sd;v=v/sd
 if arm=='tc_shuffle':
  rng=np.random.default_rng(0); ind=np.arange(len(x))
  for k in np.unique(ids):
   ii=np.flatnonzero(ids==k);ind[ii]=rng.permutation(ii)
  x=x[ind]
 torch.manual_seed(0);m=TC(x.shape[1]);o=torch.optim.AdamW(m.parameters(),lr=.001)
 xt=torch.tensor(x);yt=torch.tensor(y);vt=torch.tensor(v);wt=torch.tensor(w)
 best=float('inf');hist=[]
 for ep in range(25):
  m.train()
  for ix in torch.randperm(len(xt)).split(32):
   if len(ix)<2:continue
   o.zero_grad();loss=((m(xt[ix])-yt[ix])**2).mean();loss.backward();o.step()
  m.eval()
  with torch.no_grad():l=float(((m(vt)-wt)**2).mean())
  hist.append(l)
  if l<best:best=l;state={k:a.detach().clone() for k,a in m.state_dict().items()};epoch=ep+1
 return (state,sd,x.shape[1]),{'val_mse':best,'epoch':epoch,'history':hist,'parameters':sum(p.numel() for p in m.parameters())}
def npred(m,x,arm):
 state,sd,c=m;net=TC(c);net.load_state_dict(state);net.eval()
 with torch.no_grad():return net(torch.tensor(variant(x,arm)/sd)).numpy()
def metrics(y,p,mu,sd,valid):
 yy=(y-mu)/sd; pp=(p-mu)/sd; err=((yy-pp)**2)[:,valid].mean();ref=(yy**2)[:,valid].mean()
 cor=[]
 for j in range(6):
  if np.std(y[:,j])>1e-8 and np.std(p[:,j])>1e-8:cor.append(float(np.corrcoef(y[:,j],p[:,j])[0,1]))
 return {'n':len(y),'r2':float(1-err/ref) if ref>0 else None,'nrmse':float(np.sqrt(err)),'corr':float(np.mean(cor)) if cor else None,'corr_axes':len(cor),'axis_rmse':np.sqrt(((y-p)**2).mean(0)).tolist()}
def fit(s,pl):
 d=OUT/f'{s}-{pl}';d.mkdir(exist_ok=True);f=d/'model.pkl';r=d/'fit.json'
 if f.exists() and r.exists() and json.loads(r.read_text()).get('model_sha')==sha(f):return
 data,audit=prepare(s,pl,['train','val']);x,y,ids,h=data['train'];v,w,vid,hval=data['val']
 rec={'subject':s,'placement':pl,'n_train':len(y),'n_val':len(w),'audit':audit,'models':{},'source_sha':sha(__file__)}
 if len(y)<40 or len(w)<10:rec['excluded']='insufficient train/validation';dump(r,rec);return
 mu=y.mean(0);sd=y.std(0);valid=sd>1e-8;sd=np.maximum(sd,1e-8);yn=(y-mu)/sd;wn=(w-mu)/sd
 if not valid.any():rec['excluded']='no target variance';dump(r,rec);return
 # zero-variance axes contribute exact zero normalized training targets and are not scored
 yn[:,~valid]=0;wn[:,~valid]=0
 mod={'mu':mu,'sd':sd,'valid':valid,'context':{i:y[ids==i].mean(0) for i in np.unique(ids)},'arms':{}}
 xs=scale(x);mod['xs']=xs;mod['ridge'],rec['models']['ridge']=ridge(feats(x/xs),feats(v/xs),yn,wn)
 for arm in ARMS:
  part=d/(arm+'.pkl');jpath=d/(arm+'.json')
  if part.exists() and jpath.exists():
   rr=json.loads(jpath.read_text())
   if rr.get('sha')==sha(part) and rr.get('source_sha')==sha(__file__):mod['arms'][arm]=pickle.loads(part.read_bytes());rec['models'][arm]=rr;continue
  m,rr=neural(x,v,yn,wn,ids,arm);save(part,m);rr.update({'sha':sha(part),'source_sha':sha(__file__)});dump(jpath,rr);mod['arms'][arm]=m;rec['models'][arm]=rr
  print(s,pl,arm,rr['val_mse'],flush=True)
 a=np.isfinite(h).all(1);b=np.isfinite(hval).all(1)
 if pl!='head' and a.sum()>=40 and b.sum()>=10:
  mod['headridge'],rec['models']['headridge']=ridge(h[a],hval[b],yn[a],wn[b])
 save(f,mod);rec['model_sha']=sha(f);dump(r,rec)
def score(s,pl):
 d=OUT/f'{s}-{pl}'; rec=json.loads((d/'fit.json').read_text())
 if 'excluded'in rec:return {'subject':s,'placement':pl,'excluded':rec['excluded']}
 f=d/'model.pkl';assert sha(f)==rec['model_sha'];m=pickle.loads(f.read_bytes());data,audit=prepare(s,pl,['test']);x,y,ids,h=data['test']
 res={'subject':s,'placement':pl,'n_test':len(y),'audit':audit,'metrics':{}}
 if len(y)<10:res['excluded']='insufficient test';return res
 mu,sd,valid=m['mu'],m['sd'],m['valid'];g=lambda p:metrics(y,p,mu,sd,valid)
 res['metrics']['mean']=g(np.broadcast_to(mu,y.shape));res['metrics']['context']=g(np.stack([m['context'].get(i,mu) for i in ids]))
 pred=rp(m['ridge'],feats(x/m['xs']))*sd+mu;res['metrics']['ridge']=g(pred)
 for arm,v in m['arms'].items():
  p=npred(v,x,arm)*sd+mu;res['metrics'][arm]=g(p)
  if arm=='tc_raw':raw=p
 if 'headridge' in m:
  a=np.isfinite(h).all(1)
  if a.sum()>=10:
   p=rp(m['headridge'],h[a])*sd+mu;res['head_intersection']={'head':metrics(y[a],p,mu,sd,valid),'eeg':metrics(y[a],raw[a],mu,sd,valid)}
 return res
def main():
 pa=argparse.ArgumentParser();pa.add_argument('stage',choices=['fit','lock','score']);pa.add_argument('--subject',type=int);pa.add_argument('--placement',choices=PL);a=pa.parse_args()
 if a.stage=='fit':
  for s in ([a.subject] if a.subject else SUBS):
   for pl in ([a.placement] if a.placement else PL):fit(s,pl)
 elif a.stage=='lock':
  o={}
  for s in SUBS:
   for pl in PL:
    d=OUT/f'{s}-{pl}';f=d/'fit.json';r=json.loads(f.read_text());assert r['source_sha']==sha(__file__)
    if 'excluded' not in r:assert sha(d/'model.pkl')==r['model_sha']
    o[str(f)]=sha(f)
  dump(OUT/'LOCK.json',{'source_sha':sha(__file__),'fits':o})
 else:
  lock=json.loads((OUT/'LOCK.json').read_text());assert lock['source_sha']==sha(__file__)
  assert all(sha(k)==v for k,v in lock['fits'].items())
  for s in SUBS:
   for pl in PL:
    d=OUT/f'{s}-{pl}';res=score(s,pl);dump(d/'score.json',res);print(s,pl,res.get('n_test'),flush=True)
if __name__=='__main__':main()
