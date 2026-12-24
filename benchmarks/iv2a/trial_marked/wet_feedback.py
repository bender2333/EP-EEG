#!/usr/bin/env python3
"""Fresh feedback-day 3→4 variant: same fixed preprocessing and model as trial_study."""
import argparse,pathlib,json,numpy as np
from scipy.io import loadmat
import trial_study as core
PIN="da1f8e5f56f168d531a6fee336b7017e47cb8d7d38cc73aa559aba60f0c4cada"
def feedback_file(p,group):
 runs=np.atleast_1d(loadmat(p,squeeze_me=True,struct_as_record=False)["data"])
 assert len(runs)==(3 if group=="train" else 2)
 r=runs[2 if group=="train" else 0]
 sig=np.asarray(r.X)[:,:3].T;fs=int(r.fs);assert fs==250
 onset=np.asarray(r.trial,dtype=int).reshape(-1)-1
 lab=np.asarray(r.y,dtype=int).reshape(-1)
 assert len(onset)==len(lab) and set(lab)=={1,2}
 ans=[]
 for k in onset:
  assert 0<=k<k+4*fs<=sig.shape[-1];ans.append(sig[:,k:k+4*fs])
 assert np.isfinite(ans).all()
 return np.asarray(ans,dtype=float),lab-1,dict(session=3 if group=="train" else 4)
def load(root,manifest,dataset,sub,group):
 assert dataset=="wet"
 name=f"B{sub:02d}{'T' if group=='train' else 'E'}.mat"
 e=[r for r in json.loads(manifest.read_text()) if r["path"]==f"sourcedata/{name}"];assert len(e)==1
 r=e[0];p=root/r["path"];h=core.digest(p);assert h==r["checksum"]
 x,y,m=feedback_file(p,group)
 return x,y,[dict(name=name,sha256=h,n=len(y),class_counts=np.bincount(y,minlength=2).tolist(),**m)]
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("action",choices=("fit","lock","score"))
 for k in ("root","output","protocol"):p.add_argument("--"+k,required=True)
 a=p.parse_args();a.dataset="wet"
 assert core.digest(pathlib.Path(core.__file__))==PIN
 core.load=load;core.__file__=__file__
 core.main(a)
