#!/usr/bin/env python3
"""Private recovery of UFOP fits: strict numeric model state and signed aggregate metadata only."""
import hashlib, io, json, re, sys, tarfile
from pathlib import Path
import torch
from extension_recovery import audit
act,dst,arc,proto=sys.argv[1:]
p,a,q=map(Path,(dst,arc,proto)); h=lambda b:hashlib.sha256(b).hexdigest()
ph=h(q.read_bytes())
pattern=re.compile(r"S\d{3}-(frozen\.json|ep\.pt|bp\.pt)")
def validate(rows):
    for n,b in rows.items():
        assert pattern.fullmatch(n) and n[:4] in {f"S{i:03d}" for i in range(1,52)}
        if n.endswith(".json"):
            d=json.loads(b); assert set(d)=={"subject","epochs","train_files","protocol","trained"}
            assert d["protocol"]==ph and d["epochs"]==100 and int(n[1:4])==d["subject"]
            assert set(d["train_files"])=={f"{n[:4]}T{i:02d}R01.csv" for i in (6,7,8)}
            assert all(re.fullmatch("[0-9a-f]{64}",x) for x in d["train_files"].values())
            assert set(d["trained"])=={"bp","ep"}
            for m,v in d["trained"].items():
                assert set(v)=={"sha256","steps","parameters","row_mass"}
                assert h(rows[f"{n[:4]}-{m}.pt"])==v["sha256"] and set(v)-{"sha256"}=={"steps","parameters","row_mass"}
                assert all(type(v[k]) in {int,float} for k in ("steps","parameters","row_mass"))
        else:
            assert n[:4]+"-frozen.json" in rows
            audit(torch.load(io.BytesIO(b),weights_only=True,map_location="cpu"))
    assert len(rows)%3==0 and rows
def add(t,n,b):
    m=tarfile.TarInfo(n);m.size=len(b);t.addfile(m,io.BytesIO(b))
if act=="snapshot":
    rows={}
    for f in sorted(p.glob("S*-frozen.json")):
        for n in (f.name,f.name.replace("frozen.json","ep.pt"),f.name.replace("frozen.json","bp.pt")):
            rows[n]=(p/n).read_bytes()
    validate(rows)
    tmp=a.with_suffix(".tmp")
    with tarfile.open(tmp,"w:gz") as t:
        for n,b in rows.items(): add(t,n,b)
        add(t,"manifest.json",json.dumps({"kind":"ufop-dry-fit-only","protocol_sha256":ph,"jobs":{n:h(b) for n,b in rows.items()}}).encode())
    tmp.replace(a)
else:
    assert act=="restore"
    with tarfile.open(a,"r:gz") as t:
        m=json.load(t.extractfile("manifest.json"))
        assert m["kind"]=="ufop-dry-fit-only" and m["protocol_sha256"]==ph
        assert all(x.isfile() for x in t.getmembers()) and len(t.getnames())==len(m["jobs"])+1 and set(t.getnames())==set(m["jobs"])|{"manifest.json"}
        rows={n:t.extractfile(n).read() for n in m["jobs"]}
    assert all(h(rows[n])==v for n,v in m["jobs"].items())
    validate(rows);p.mkdir(parents=True,exist_ok=True)
    for n in sorted(rows,key=lambda x:x.endswith(".json")):
        f=p/n
        if f.exists():
            if n.endswith(".json") or (p/(n[:4]+"-frozen.json")).exists():
                assert h(f.read_bytes())==h(rows[n]);continue
        t=f.with_suffix(".tmp");t.write_bytes(rows[n]);t.replace(f)
    print("verified/restored",len(rows))
