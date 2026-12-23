import hashlib,json,pathlib,numpy as np
p=pathlib.Path("ep-ufop")
grid=json.loads((p/"grid.json").read_text())
assert grid["protocol"]==hashlib.sha256((p/"protocol.json").read_bytes()).hexdigest()
assert len(grid["weights"])==102
out={}
z={m:[] for m in ("ep","bp","lda")}
for i in range(1,52):
 r=json.loads((p/f"S{i:03d}-score.json").read_text())
 assert r["subject"]==i and r["epochs"]==100 and r["protocol"]==grid["protocol"]
 assert set(r["train_files"])=={f"S{i:03d}T{t:02d}R01.csv" for t in (6,7,8)}
 assert set(r["test_files"])=={f"S{i:03d}T{t:02d}R02.csv" for t in (6,7,8)}
 for m in ("bp","ep"):
  assert grid["weights"][f"S{i:03d}-{m}.pt"]==r["trained"][m]["sha256"]
  assert r["trained"][m]["row_mass"]<=.250001 and r["trained"][m]["steps"]==300
 for m in z:
  q=r["scores"][m];cm=np.array(q["cm"]);assert cm.shape==(3,3) and (cm.sum(1)==12).all()
  assert np.isclose(cm.trace()/36,q["acc"]) and np.isclose((q["acc"]-1/3)/(2/3),q["kappa"])
  z[m].append([q["acc"],q["kappa"]])
out["methods"]={m:{"mean":np.mean(v,axis=0).tolist(),"by_subject":v} for m,v in z.items()}
R=np.random.default_rng(611).integers(0,51,(100000,51))
def pair(d):
 return {"mean_pp":float(d.mean()),"ci95_pp":np.quantile(d[R].mean(1),[.025,.975]).tolist()}
out["deltas"]={f"ep-{m}":pair((np.array(z["ep"])[:,0]-np.array(z[m])[:,0])*100) for m in ("bp","lda")}
out["above_chance"]={m:pair((np.array(v)[:,0]-1/3)*100) for m,v in z.items()}
print(json.dumps(out,indent=2))
