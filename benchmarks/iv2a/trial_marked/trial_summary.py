import argparse,json,pathlib,numpy as np
p=argparse.ArgumentParser();p.add_argument("results",type=pathlib.Path);p.add_argument("count",type=int);a=p.parse_args()
rs=[json.loads((a.results/f"{i:02d}-score.json").read_text()) for i in range(1,a.count+1)]
assert all(r["subject"]==i for i,r in enumerate(rs,1))
out={}
for m in ("ep","bp","lda"):
 v=np.array([[r["scores"][m][k] for k in ("acc","balanced","kappa")] for r in rs]);out[m]={"mean":v.mean(0).tolist(),"by_participant":v.tolist()}
 for r in rs:
  cm=np.array(r["scores"][m]["cm"])
  assert cm.sum()==sum(x["n"] for x in r["test"]) and np.isclose(cm.trace()/cm.sum(),r["scores"][m]["acc"])
rng=np.random.default_rng(611).integers(0,a.count,(100000,a.count))
def paired(d):return {"pp":float(d.mean()*100),"ci95_pp":(np.quantile(d[rng].mean(1),[.025,.975])*100).tolist()}
q={m:np.array(v["by_participant"])[:,1] for m,v in out.items()}
print(json.dumps({"methods":out,"delta":{m:paired(q["ep"]-q[m]) for m in ("bp","lda")},"above_chance":{m:paired(v-.5) for m,v in q.items()},"trial_count":{k:sum(x["n"] for r in rs for x in r[k]) for k in ("train","test")},"excluded_short":{k:np.sum([x.get("too_short",[0,0]) for r in rs for x in r[k]],axis=0).tolist() for k in ("train","test")}},indent=2))
