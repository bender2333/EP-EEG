#!/usr/bin/env python3
"""Frozen trial-marked dry and separate wet cross-day experiments; no synthetic data."""
import argparse, json, pathlib, hashlib, re, os
import numpy as np
from scipy.signal import butter,sosfiltfilt
from scipy.linalg import eigh
from scipy.special import softmax
from scipy.io import loadmat
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import confusion_matrix, balanced_accuracy_score, cohen_kappa_score

HELD={"BW120.dat","CV350.dat","NT48.dat"}
BANDS=((8,12),(12,16),(16,24),(24,30),(8,30))
METHODS=("ep","bp","lda")
SEED=0
EPOCHS=150
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def atomic(p,d):
 q=p.with_suffix(".tmp");q.write_text(json.dumps(d,indent=2)+"\n");q.replace(p)
def shin_file(p):
 b=p.read_bytes()
 first=b.split(b"\n",1)[0].decode("ascii")
 val=lambda k:re.search(k+r"=\s*(\S+)",first)[1]
 h,c,n=int(val("HeaderLen")),int(val("SourceCh")),int(val("StatevectorLen"))
 assert c==16 and val("DataFormat")=="float32"
 header=b[:h].decode("latin1")
 assert re.search(r"SamplingRate=\s*250Hz",header)
 st={}
 for name,bits,init,byte,bit in re.findall(r"^(\w+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s*$",header.split("[ Parameter Definition ]")[0],re.M):
  st[name]=tuple(map(int,(bits,byte,bit)))
 x=np.frombuffer(b[h:],dtype=np.dtype([("eeg","<f4",(c,)),("state","u1",(n,))]))
 def state(name):
  width,byte,bit=st[name]; v=np.zeros(len(x),dtype=np.uint64)
  for j in range((width+bit+7)//8):v|=x["state"][:,byte+j].astype(np.uint64)<<(8*j)
  return ((v>>bit)&((1<<width)-1)).astype(np.int32)
 fb=state("Feedback")!=0;target=state("TargetCode")
 starts=np.flatnonzero(np.diff(fb.astype(np.int8),prepend=0)==1)
 stops=np.flatnonzero(np.diff(fb.astype(np.int8),append=0)==-1)+1
 assert len(starts)==len(stops)
 ans=[];y=[];orig=[0,0];excluded=[0,0]
 for a,z in zip(starts,stops):
  lab=target[a]
  assert lab in (1,2) and np.all(target[a:z]==lab)
  lab-=1
  orig[lab]+=1
  # only complete one-second active-control windows; never include post-hit signal
  if z-a<250:excluded[lab]+=1;continue
  ans.append(x["eeg"][a:a+250].T.copy());y.append(lab)
 assert min(orig)>0 and sum(orig)<=24 and np.isfinite(ans).all()
 return np.array(ans,dtype=float),np.array(y),dict(original=orig,too_short=excluded)
def wet_file(p,group):
 # B01T contains training days 1,2,3. Each record is an explicitly labelled run.
 s=loadmat(p,squeeze_me=True,struct_as_record=False)["data"]
 runs=np.atleast_1d(s)
 assert len(runs)==3
 r=runs[0 if group=="train" else 1]
 sig=np.asarray(r.X)[:,:3].T;fs=int(r.fs);assert fs==250
 onset=np.asarray(r.trial,dtype=int).reshape(-1)-1
 lab=np.asarray(r.y,dtype=int).reshape(-1)
 assert len(onset)==len(lab) and set(lab)=={1,2}
 ans=[];y=[]
 # MAT trial positions coincide with NEMAR class-cue samples; 4 s imagery.
 for j,k in zip(onset,lab):
  a=j;z=a+4*fs;assert 0<=a<z<=sig.shape[-1]
  ans.append(sig[:,a:z]);y.append(k-1)
 assert np.isfinite(ans).all()
 return np.asarray(ans,dtype=float),np.asarray(y),dict(session=1 if group=="train" else 2)
def load(root,manifest,dataset,sub,group):
 rows=json.loads(manifest.read_text())
 if dataset=="dry":
  items=[r for r in rows if r["path"].startswith(f"sourcedata/S{sub:02d}_") and r["path"].endswith(".dat") and (pathlib.Path(r["path"]).name in HELD)==(group=="test")]
  assert len(items)==(3 if group=="test" else 8)
 else:
  items=[r for r in rows if r["path"]==f"sourcedata/B{sub:02d}T.mat"];assert len(items)==1
 seen=set();X=[];Y=[];meta=[]
 for r in items:
  p=root/r["path"];h=digest(p);assert h==r["checksum"]
  if h in seen:continue
  seen.add(h)
  x,y,m=shin_file(p) if dataset=="dry" else wet_file(p,group)
  X.extend(x);Y.extend(y);meta.append(dict(name=p.name,sha256=h,n=len(y),class_counts=np.bincount(y,minlength=2).tolist(),**m))
 return np.asarray(X),np.asarray(Y),meta
def filterbank(X):
 return [sosfiltfilt(butter(4,b,btype="bandpass",fs=250,output="sos"),X,axis=-1) for b in BANDS]
def features(banks,W=None,y=None):
 vals=[];ws=[]
 for j,x in enumerate(banks):
  z=x-x.mean(-1,keepdims=True)
  cov=z@z.transpose(0,2,1); cov/=np.trace(cov,axis1=1,axis2=2)[:,None,None].clip(1e-12)
  c=x.shape[1];dim=2 if c>=4 else 1
  if W is None:
   a=cov[y==0].mean(0);b=cov[y==1].mean(0);eye=np.eye(c)/c
   a=.95*a+.05*eye;b=.95*b+.05*eye
   _,v=eigh(a,a+b)
   w=v[:,np.r_[0:dim,c-dim:c]].T;ws.append(w)
  else:w=W[j]
  u=w@z;vv=u.var(-1);vals.append(np.log(vv.clip(1e-12)/vv.sum(1,keepdims=True).clip(1e-12)))
 return np.concatenate(vals,axis=1),np.stack(ws) if W is None else W
def solve(d,w,y=None,beta=0.,initial=None):
 s=np.zeros_like(d) if initial is None else initial.copy()
 for _ in range(18):
  u=d+s@w-(beta*(softmax(s,axis=1)-y) if y is not None else 0)
  res=np.max(np.abs(u-s));s=u
 assert res<1e-5
 return s
def fit(X,y,m):
 rng=np.random.default_rng(SEED);n=X.shape[1];h=12
 p=[rng.normal(0,1/np.sqrt(n),(n,h)),np.zeros(h),rng.normal(0,1/np.sqrt(h),(h,2)),np.zeros(2),np.zeros(1)]
 y=np.eye(2)[y];M=[np.zeros_like(a) for a in p];V=[q.copy() for q in M];step=0
 for _ in range(EPOCHS):
  for ids in np.array_split(rng.permutation(len(X)),max(1,(len(X)+23)//24)):
   a,b,c,d,j=p;H=np.tanh(X[ids]@a+b);D=H@c+d;W=np.array([[0.,j[0]],[j[0],0.]])
   free=solve(D,W)
   if m=="ep":
    beta=.02;plus=solve(D,W,y[ids],beta,free);minus=solve(D,W,y[ids],-beta,free)
    gD=-(plus-minus)/(2*beta*len(ids));gj=np.array([-np.mean(plus[:,0]*plus[:,1]-minus[:,0]*minus[:,1])/(2*beta)])
   else:
    g=(softmax(free,axis=1)-y[ids])/len(ids)
    gD=g@np.linalg.inv(np.eye(2)-W)
    gj=np.array([np.sum(gD[:,0]*free[:,1]+gD[:,1]*free[:,0])])
   gh=(gD@c.T)*(1-H*H)
   grad=[X[ids].T@gh,gh.sum(0),H.T@gD,gD.sum(0),gj]
   step+=1
   for i,g in enumerate(grad):
    g=g+.001*p[i];M[i]=.9*M[i]+.1*g;V[i]=.999*V[i]+.001*g*g
    p[i]-=.001*(M[i]/(1-.9**step))/(np.sqrt(V[i]/(1-.999**step))+1e-8)
   p[-1]=np.clip(p[-1],-.25,.25)
 return p,step
def infer(X,p):
 a,b,c,d,j=p;D=np.tanh(X@a+b)@c+d;return np.argmax(solve(D,np.array([[0,j[0]],[j[0],0]])),axis=1)
def main(a):
 root=pathlib.Path(a.root);out=pathlib.Path(a.output);out.mkdir(exist_ok=True,parents=True)
 manifest=root/("shin-manifest.json" if a.dataset=="dry" else "wet-manifest.json")
 cfg=json.loads(pathlib.Path(a.protocol).read_text())
 assert cfg["script_sha256"]==digest(pathlib.Path(__file__)) and cfg["manifest_sha256"][a.dataset]==digest(manifest)
 subjects=range(1,11 if a.dataset=="dry" else 10)
 if a.action=="lock":
  assert not (out/"lock.json").exists() and not list(out.glob("*-score.json"))
  files={}
  for s in subjects:
   f=out/f"{s:02d}-fit.json";p=f.with_suffix(".npz")
   r=json.loads(f.read_text());assert r["checkpoint_sha256"]==digest(p)
   files[f.name]=digest(f);files[p.name]=digest(p)
  atomic(out/"lock.json",dict(protocol=digest(pathlib.Path(a.protocol)),files=files));return
 for sub in subjects:
  f=out/f"{sub:02d}-fit.json";p=f.with_suffix(".npz");scored=out/f"{sub:02d}-score.json"
  if (f if a.action=="fit" else scored).exists():continue
  if a.action=="fit":
   assert not(out/"lock.json").exists()
   x,y,meta=load(root,manifest,a.dataset,sub,"train")
   z,w=features(filterbank(x),y=y);mu=z.mean(0);sd=z.std(0).clip(1e-5);z=np.clip((z-mu)/sd,-8,8)
   clf=LinearDiscriminantAnalysis(solver="lsqr",shrinkage="auto").fit(z,y)
   save=dict(w=w,mu=mu,sd=sd,lda_coef=clf.coef_,lda_intercept=clf.intercept_)
   for m in ("ep","bp"):
    pars,step=fit(z,y,m)
    for i,v in enumerate(pars):save[m+str(i)]=v
   np.savez(p,**save)
   atomic(f,dict(subject=sub,train=meta,epochs=EPOCHS,steps=step,checkpoint_sha256=digest(p),protocol=digest(pathlib.Path(a.protocol))))
  else:
   lock=json.loads((out/"lock.json").read_text());assert lock["protocol"]==digest(pathlib.Path(a.protocol))
   assert lock["files"][f.name]==digest(f) and lock["files"][p.name]==digest(p)
   r=json.loads(f.read_text())
   x,y,meta=load(root,manifest,a.dataset,sub,"test")
   if a.dataset=="dry":assert not {a["sha256"] for a in r["train"]}&{a["sha256"] for a in meta}
   d=np.load(p,allow_pickle=False)
   z,_=features(filterbank(x),W=d["w"]);z=np.clip((z-d["mu"])/d["sd"],-8,8)
   pred={"lda":(z@d["lda_coef"].T+d["lda_intercept"]).ravel()>0}
   for m in ("ep","bp"):pred[m]=infer(z,[d[m+str(i)] for i in range(5)])
   stats={m:dict(acc=float(np.mean(y==v)),balanced=float(balanced_accuracy_score(y,v)),kappa=float(cohen_kappa_score(y,v)),cm=confusion_matrix(y,v,labels=[0,1]).tolist()) for m,v in pred.items()}
   atomic(scored,dict(r,test=meta,scores=stats))
  print(a.dataset,a.action,sub,flush=True)
if __name__=="__main__":
 p=argparse.ArgumentParser()
 p.add_argument("dataset",choices=("dry","wet"));p.add_argument("action",choices=("fit","lock","score"))
 for k in ("root","output","protocol"):p.add_argument("--"+k,required=True)
 main(p.parse_args())
