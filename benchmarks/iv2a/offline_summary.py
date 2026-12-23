import json,pathlib,hashlib,itertools
import numpy as np
p=pathlib.Path("ep-ablation")
c=json.loads((p/"protocol.json").read_text())
M=("native-ep","native-bp","dense-ep","dense-bp")
rows={}
out={}
for m in M:
 rr=[]
 for s in range(1,10):
  f=p/f"t-screen-{m}-A{s:02d}-s0-e150.json"
  r=json.loads(f.read_text())
  assert (r["method"],r["subject"],r["seed"],r["epochs"])==(m,s,0,150)
  assert r["source_sha256"]==c["train_data"][f"A{s:02d}T.mat"]
  assert r["candidate_source_sha256"]==c["script_sha256"]
  assert r["checkpoint_sha256"]==hashlib.sha256(f.with_suffix(".pt").read_bytes()).hexdigest()
  assert r["split"]=="T runs 0–3 train; runs 4–5 validation" and r["observed_row_mass"]<=.250001
  h=r["history"][-1]; assert h["epoch"]==150
  rr.append([h["accuracy"],h["cohen_kappa"],h["cumulative_qualified"]])
  rows[f.name]=r
 out[m]=np.array(rr)
rng=np.random.default_rng(611);idx=rng.integers(0,9,(100000,9))
nE,nB,dE,dB=[out[m][:,0]*100 for m in M]
deltas={"native_ep_minus_bp":nE-nB,"dense_ep_minus_bp":dE-dB,"native_minus_dense_ep":nE-dE,"native_minus_dense_bp":nB-dB,"interaction":(nE-nB)-(dE-dB)}
summary={"arms":{k:{"mean":v.mean(0).tolist(),"by_subject":v.tolist()} for k,v in out.items()},"deltas_pp":{k:{"mean":float(v.mean()),"ci95":np.quantile(v[idx].mean(1),[.025,.975]).tolist(),"by_subject":v.tolist()} for k,v in deltas.items()}}
print(json.dumps(summary))
