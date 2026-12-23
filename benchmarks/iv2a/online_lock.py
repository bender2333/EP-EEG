#!/usr/bin/env python3
import json, sys, hashlib
from pathlib import Path
p=Path(sys.argv[1])
sha=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
prot=sha(p/"protocol.json")
files=[p/f"tune-A{i:02d}.json" for i in range(1,10)]
rows=[json.loads(x.read_text()) for x in files]
for i,r in enumerate(rows,1):
    assert r["subject"]==i and r["stage"]=="tune" and r["protocol_sha256"]==prot
option={}
for lr in ("0.005","0.02","0.08"):
    vals=[r["results"][lr][str(k)][m]["post10"]["acc"] for r in rows for k in (2,5,10) for m in ("ep","bp")]
    option[lr]=sum(vals)/len(vals)
result={"protocol_sha256":prot,"lr":float(max(option,key=option.get)),"tune_options":option,"tune":[sha(x) for x in files]}
with (p/"lock.json").open("x") as f: json.dump(result,f,indent=2)
print(result)
