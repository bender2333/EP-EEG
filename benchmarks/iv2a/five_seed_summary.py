"""Summarize complete five-seed results; bootstrap at participant level."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

def read(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
p=argparse.ArgumentParser()
for k in ("old","new","baseline"):p.add_argument(k,type=Path)
a=p.parse_args()
release={}
scores={}
for seed in range(5):
 root=a.old if seed==0 else a.new
 lock=read(root/"grid-frozen.json")
 for sub in range(1,10):
  for m in ("ep","bp"):
   k=f"frozen-{m}-A{sub:02d}-s{seed}"
   r=read(root/(k+".json"))
   assert (r["method"],r["subject"],r["seed"],r["epochs"])==(m,sub,seed,1000)
   assert r["checkpoint_sha256"]==lock["checkpoints"][k] and r["protocol_sha256"]==lock["protocol_sha256"]
   assert r["train_split"]=="T runs 0–5" and r["test_split"]=="E runs 0–5"
   assert r["qualification"]==1 and r["observed_row_mass"]<=.250001
   n=sum(map(sum,r["confusion"]))
   assert n==288 and abs(sum(r["confusion"][i][i] for i in range(4))/n-r["accuracy"])<1e-12
   scores[m,sub,seed]=(r["accuracy"],r["cohen_kappa"])
   if seed:release[k+".json"]=r
  for m in ("TCFormer","ATCNet"):
   r=read(a.baseline/f"archived-{m}-A{sub:02d}-s{seed}.json")
   assert (r["model"],r["subject"],r["seed"],r["epochs"])==(m,sub,seed,1000)
   assert not r["preprocessing"]["interaug"] and r["test_split"]=="E runs 0,1,2,3,4,5"
   assert r["preprocessing"]["start"]==(0 if m=="TCFormer" else -0.5)
   scores[m,sub,seed]=(r["accuracy"],r["cohen_kappa"])
methods=("ep","bp","TCFormer","ATCNet")
mat={m:np.array([[scores[m,sub,seed] for seed in range(5)] for sub in range(1,10)]) for m in methods}
avg={m:x.mean(axis=1) for m,x in mat.items()}
assert len(release)==72 and len(read(a.new/"grid-frozen.json")["checkpoints"])==72
idx=np.random.default_rng(611).integers(0,9,(100000,9))
out={}
for m in ("bp","TCFormer"):
 diff=(avg["ep"][:,0]-avg[m][:,0])*100
 out[m]={"mean":float(diff.mean()),"per_subject":diff.tolist(),
         "ci_percentile_95":np.quantile(diff[idx].mean(axis=1),[.025,.975]).tolist()}
print(json.dumps({"means":{m:x.mean(axis=0).tolist() for m,x in avg.items()},
                  "by_subject":{m:x.tolist() for m,x in avg.items()},
                  "by_seed":{m:x.mean(axis=0).tolist() for m,x in mat.items()},
                  "delta":out},indent=2))
