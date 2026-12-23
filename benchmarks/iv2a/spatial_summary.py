import hashlib,json,pathlib
import numpy as np
p=pathlib.Path("ep-spatial")
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
lock=json.loads((p/"lock.json").read_text()); cfg=json.loads((p/"protocol.json").read_text()); lr=str(lock["lr"])
rows=[json.loads((p/f"eval-A{i:02d}.json").read_text()) for i in range(1,10)]
for i,r in enumerate(rows,1):
 assert r["subject"]==i and r["stage"]=="eval" and r["protocol_sha256"]==lock["protocol_sha256"]==sha(p/"protocol.json")
 assert r["input_sha256"]==cfg["data_sha"][f"A{i:02d}E.mat"]
 assert sha(p/f"tune-A{i:02d}.json")==lock["tune"][i-1]
R=np.random.default_rng(611).integers(0,9,(100000,9));out={}
for k in ("2","5","10"):
 ar={m:[r["results"][lr][k][m] for r in rows] for m in ("none","bp","ep")}
 n=int(k)
 by={}; gaps={}
 for m,rs in ar.items():
  v=np.array([[r[seg]["acc"] for seg in ("post10","early","late","full")] for r in rs])
  ka=np.array([r["post10"]["kappa"] for r in rs])
  for r in rs:
   assert [r[seg]["n"] for seg in ("post10","early","late","full")]==[278,38,240,288]
   for seg in ("post10","early","late","full"):
    cm=np.array(r[seg]["confusion"]); assert cm.sum()==r[seg]["n"] and np.isclose(cm.trace()/cm.sum(),r[seg]["acc"])
   assert len(r["update_ms"])==(0 if m=="none" else n)
  lat=np.array([x for r in rs for x in r["update_ms"]])
  by[m]=dict(acc=v.mean(0).tolist(),post10_kappa=float(ka.mean()),post10_by_subject=v[:,0].tolist(),cpu_ms_med=None if not len(lat) else float(np.median(lat)),cpu_ms_p95=None if not len(lat) else float(np.quantile(lat,.95)),misses=sum(r["misses"] for r in rs),refused=sum(r["refused"] for r in rs),accepted=sum(r["nupd"] for r in rs))
 for a,b in (("ep","none"),("bp","none"),("ep","bp")):
  d=(np.array(by[a]["post10_by_subject"])-by[b]["post10_by_subject"])*100
  gaps[a+"-"+b]=dict(mean=float(d.mean()),ci95=np.quantile(d[R].mean(1),[.025,.975]).tolist())
 out[k]=dict(arms=by,delta_pp=gaps)
print(json.dumps(out))
