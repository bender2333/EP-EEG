"""Private checkpoints only. Verifies pinned source hash and never saves EEG inputs."""
import argparse, hashlib, io, json, re, tarfile
from pathlib import Path
import torch
import numpy as np
from numpy.core.multiarray import scalar
SAFE = [scalar, np.dtype, type(np.dtype("float64")), type(np.dtype("float32"))]

PAT = re.compile(r"t-screen-(native|dense)-(ep|bp)-A0[1-9]-s0-e150\.resume\.pt")
KEYS = {"model","optimizer","schedule","protocol","epoch","qualified","observed","history","rng"}
def sha(b): return hashlib.sha256(b).hexdigest()

def validate(data, expected):
    with torch.serialization.safe_globals(SAFE):
        state = torch.load(io.BytesIO(data), weights_only=True, map_location="cpu")
    assert set(state) == KEYS
    assert state["protocol"][6] == expected
    assert 0 < state["epoch"] <= 150
    for a in (state["model"], state["optimizer"], state["schedule"], state["rng"]):
        inspect(a)
    return state["epoch"]

def inspect(a):
    if isinstance(a, torch.Tensor):
        assert a.numel() <= 100_000
    elif isinstance(a, dict):
        for k, v in a.items():
            assert isinstance(k, (str,int))
            inspect(v)
    elif isinstance(a, (list,tuple)):
        for v in a: inspect(v)
    else:
        assert a is None or isinstance(a,(int,float,bool,np.floating)),type(a)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("snapshot","restore")); p.add_argument("output",type=Path)
    p.add_argument("archive",type=Path); p.add_argument("source",type=Path)
    p.add_argument("branch_commit")
    a=p.parse_args(); source=sha(a.source.read_bytes())
    assert re.fullmatch(r"[a-f0-9]{40}",a.branch_commit)
    if a.action=="snapshot":
        entries={}
        temp=a.archive.with_suffix(".tmp")
        def add(t,n,d):
            i=tarfile.TarInfo(n);i.size=len(d);t.addfile(i,io.BytesIO(d))
        with tarfile.open(temp,"w:gz") as t:
            for f in sorted(a.output.glob("*.resume.pt")):
                if not PAT.fullmatch(f.name): continue
                b=f.read_bytes()
                entries[f.name]={"epoch":validate(b,source),"sha256":sha(b)}
                add(t,f.name,b)
            assert entries
            add(t,"manifest.json",json.dumps({"kind":"ep-offline-ablation","branch":"ep-eeg/tcformer-atcnet-repro","source_sha256":source,"commit":a.branch_commit,"jobs":entries}).encode())
        temp.replace(a.archive)
        print(json.dumps(dict(path=str(a.archive.resolve()),size=a.archive.stat().st_size,sha256=sha(a.archive.read_bytes()),jobs=entries)))
    else:
        with tarfile.open(a.archive,"r:gz") as t:
            assert all(m.isfile() for m in t.getmembers())
            man=json.load(t.extractfile("manifest.json"))
            assert man["kind"]=="ep-offline-ablation"
            assert man["source_sha256"]==source and man["commit"]==a.branch_commit
            assert set(t.getnames())==set(man["jobs"])|{"manifest.json"}
            ready=[]
            for n, meta in man["jobs"].items():
                assert PAT.fullmatch(n)
                b=t.extractfile(n).read()
                assert sha(b)==meta["sha256"] and validate(b,source)==meta["epoch"]
                f=a.output/n
                if f.with_name(n.replace(".resume.pt",".json")).exists(): continue
                if f.exists() and validate(f.read_bytes(),source)>=meta["epoch"]: continue
                ready.append((f,b))
            for f,b in ready:
                tmp=f.with_suffix(".tmp");tmp.write_bytes(b);tmp.replace(f)
            print("restored", len(ready))
if __name__=="__main__":main()
