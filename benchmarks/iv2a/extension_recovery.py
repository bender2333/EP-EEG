"""Private archive for frozen EP fit grid. No raw EEG, E scores, or logs."""
import argparse, hashlib, io, json, re, tarfile
from pathlib import Path
import numpy as np
import torch
from numpy.core.multiarray import scalar

ALLOW = [scalar,np.dtype,type(np.dtype("float64")),type(np.dtype("float32"))]
KEY = re.compile(r"frozen-(ep|bp)-A0[1-9]-s[1-4]\.(resume\.pt|pt|frozen\.json)")
RESUME = {"model","optimizer","schedule","rng","epoch","protocol","qualified","observed"}
def sha(b):return hashlib.sha256(b).hexdigest()
def audit(value):
    if isinstance(value,torch.Tensor):
        assert value.numel()<=100_000
    elif isinstance(value,dict):
        for k,v in value.items():
            assert isinstance(k,(str,int))
            audit(v)
    elif isinstance(value,(list,tuple)):
        for v in value:audit(v)
    else:
        assert value is None or isinstance(value,(int,float,np.floating,bool)),type(value)

def valid(n,b,proto):
    assert KEY.fullmatch(n)
    if n.endswith(".frozen.json"):
        z=json.loads(b)
        assert z["protocol_sha256"]==proto
        return int(z["epochs"])
    with torch.serialization.safe_globals(ALLOW):
        o=torch.load(io.BytesIO(b),weights_only=True,map_location="cpu")
    if n.endswith(".resume.pt"):
        assert set(o)==RESUME and o["protocol"]["protocol_sha256"]==proto
        for v in ("model","optimizer","schedule","rng"):audit(o[v])
        return int(o["epoch"])
    assert set(o)>= {"rec","offdiag"}
    audit(o)
    return None

def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("snapshot","restore"));p.add_argument("directory",type=Path)
    p.add_argument("archive",type=Path);p.add_argument("protocol",type=Path)
    a=p.parse_args(); proto=sha(a.protocol.read_bytes())
    if a.action=="snapshot":
        temp=a.archive.with_suffix(".tmp"); rows={}
        def add(t,n,b):
            i=tarfile.TarInfo(n);i.size=len(b);t.addfile(i,io.BytesIO(b))
        with tarfile.open(temp,"w:gz") as t:
            for f in sorted(a.directory.iterdir()):
                if not KEY.fullmatch(f.name):continue
                if f.name.endswith(".resume.pt") and f.with_name(f.name.replace(".resume.pt",".frozen.json")).exists():continue
                if f.name.endswith(".pt") and not f.name.endswith(".resume.pt") and not f.with_suffix(".frozen.json").exists():continue
                b=f.read_bytes();rows[f.name]={"epoch":valid(f.name,b,proto),"sha256":sha(b)};add(t,f.name,b)
            assert rows
            add(t,"manifest.json",json.dumps(dict(kind="ep-final-grid",protocol_sha256=proto,jobs=rows)).encode())
        temp.replace(a.archive)
        print(json.dumps(dict(path=str(a.archive.resolve()),size=a.archive.stat().st_size,sha256=sha(a.archive.read_bytes()),jobs=rows)))
    else:
        with tarfile.open(a.archive,"r:gz") as t:
            assert all(m.isfile() for m in t.getmembers())
            manifest=json.load(t.extractfile("manifest.json"))
            assert manifest["kind"]=="ep-final-grid" and manifest["protocol_sha256"]==proto
            rows=manifest["jobs"];assert set(t.getnames())==set(rows)|{"manifest.json"}
            pending={}
            for n,m in rows.items():
                b=t.extractfile(n).read()
                assert sha(b)==m["sha256"] and valid(n,b,proto)==m["epoch"]
                pending[n]=b
            for n,b in pending.items():
                if n.endswith(".frozen.json"):
                    weights=n.replace(".frozen.json",".pt")
                    assert weights in pending and json.loads(b)["checkpoint_sha256"]==sha(pending[weights])
            for n,b in pending.items():
                f=a.directory/n
                if f.exists():
                    current=f.read_bytes()
                    if sha(current)==sha(b):continue
                    if n.endswith(".resume.pt") and valid(n,current,proto)>=rows[n]["epoch"]:continue
                    if not n.endswith(".resume.pt"):raise RuntimeError("Refusing to overwrite different frozen data")
                tmp=f.with_name(n+".tmp");tmp.write_bytes(b);tmp.replace(f)
            print("verified/restored",len(pending))
if __name__=="__main__":main()
