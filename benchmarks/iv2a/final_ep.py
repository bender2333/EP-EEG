"""Frozen T→E fit/scoring entry point (never use E for selection)."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from numpy.core.multiarray import scalar
from sklearn.metrics import accuracy_score, confusion_matrix, cohen_kappa_score
from torch import nn

from baseline import fit_scaler, git_sha, load_session, loader, scale_x, sha256
from tc_linear_output import EquilibriumDecoder, TCFormerDrive

SAFE = [scalar, np.dtype, type(np.dtype("float64")), type(np.dtype("float32"))]
PP = dict(sfreq=250, start=0., stop=0., low_cut=None, high_cut=None)
UPSTREAM = "701a361640708ef1cc07cf22660d47edc6d9bf3c"

def save(state, file):
    tmp = file.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(file)

def obj(state, file):
    tmp = file.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2)+"\n")
    tmp.replace(file)

def read(file):
    with torch.serialization.safe_globals(SAFE):
        return torch.load(file, weights_only=True, map_location="cpu")

def hashes(path):
    return {f.name: sha256(f) for f in path}

def run(args):
    import mne
    from pytorch_lightning import seed_everything

    mne.set_log_level("WARNING")
    torch.set_num_threads(args.threads)
    seed_everything(args.seed)
    expected = json.loads(args.protocol.read_text())
    source = hashes([Path(__file__), Path(sys.modules["tc_linear_output"].__file__), Path(sys.modules["baseline"].__file__)])
    assert expected["source_sha256"]==source and expected["official_upstream_commit"]==git_sha(args.upstream)==UPSTREAM
    assert args.seed in expected["seeds"] and args.subject in expected["subjects"] and args.method in expected["methods"]
    assert expected["preprocessing"]==PP
    epochs, batch = expected["epochs"], expected["batch_size"]
    protocol_sha = sha256(args.protocol)
    t = args.data/f"A{args.subject:02d}T.mat"
    train_sha=sha256(t)
    assert train_sha == expected["dataset_sha256"][t.name]
    args.output.mkdir(parents=True,exist_ok=True)
    label = f"frozen-{args.method}-A{args.subject:02d}-s{args.seed}"
    fitting = args.output/(label+".resume.pt")
    ckpt = args.output/(label+".pt")
    frozen = args.output/(label+".frozen.json")
    scored = args.output/(label+".json")
    model = EquilibriumDecoder()
    model.drive=TCFormerDrive(args.upstream,args.seed,None)
    ident = dict(protocol_sha256=protocol_sha, sources=source, upstream=UPSTREAM, train_data_sha256=train_sha,
                 config_sha256=model.drive.config_sha256, seed=args.seed, subject=args.subject, method=args.method,
                 epochs=epochs, batch_size=batch, threads=args.threads, train_split="T runs 0–5")
    lock_path=args.output/"grid-frozen.json"
    if args.action=="lock":
        assert not lock_path.exists()
        signatures={}
        for method in expected["methods"]:
            for sub in expected["subjects"]:
                for seed in expected["seeds"]:
                    k=f"frozen-{method}-A{sub:02d}-s{seed}"
                    f=json.loads((args.output/(k+".frozen.json")).read_text())
                    assert (f["method"],f["subject"],f["seed"]) == (method,sub,seed)
                    assert f["protocol_sha256"]==protocol_sha and f["checkpoint_sha256"]==sha256(args.output/(k+".pt"))
                    signatures[k]=f["checkpoint_sha256"]
        obj(dict(protocol_sha256=protocol_sha,checkpoints=signatures),lock_path)
        return
    if args.action=="score":
        lock=json.loads(lock_path.read_text())
        assert lock["protocol_sha256"]==protocol_sha and lock["checkpoints"][label]==sha256(ckpt)
        assert not scored.exists() and frozen.is_file() and ckpt.is_file()
        f=json.loads(frozen.read_text())
        assert all(f[key]==value for key,value in ident.items()) and f["checkpoint_sha256"]==sha256(ckpt)
        model.load_state_dict(read(ckpt))
    x,y=load_session(t,PP,range(6))
    scaler=fit_scaler(x)
    if args.action=="score":
        model.eval()
        e=args.data/f"A{args.subject:02d}E.mat"
        test_sha=sha256(e)
        assert test_sha==expected["dataset_sha256"][e.name]
        xx,yy=load_session(e,PP,range(6))
        pred=[]
        with torch.no_grad():
            for bx,_ in loader(scale_x(scaler,xx),yy,batch,train=False):
                free,resid=model.solve(model.drive(bx),model.weights())
                assert bool((resid<=1e-5).all())
                pred+=model.logits(free).argmax(-1).tolist()
        obj(dict(f,test_split="E runs 0–5",test_data_sha256=test_sha,accuracy=accuracy_score(yy,pred),
                 cohen_kappa=cohen_kappa_score(yy,pred),confusion=confusion_matrix(yy,pred,labels=[0,1,2,3]).tolist()),scored)
        return
    if frozen.exists():
        f=json.loads(frozen.read_text())
        assert all(f[key]==value for key,value in ident.items()) and f["checkpoint_sha256"]==sha256(ckpt)
        return
    from utils.lr_scheduler import linear_warmup_cosine_decay
    optim=torch.optim.Adam(model.parameters(),lr=0.0009,betas=(0.5,0.999),weight_decay=0.001)
    schedule=torch.optim.lr_scheduler.LambdaLR(optim,linear_warmup_cosine_decay(20,epochs))
    train=loader(scale_x(scaler,x),y,batch,train=True)
    initial,qualified,observed=1,0,0
    if fitting.is_file():
        state=read(fitting)
        assert state["protocol"]==ident
        model.load_state_dict(state["model"])
        optim.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        torch.set_rng_state(state["rng"])
        initial,qualified,observed=state["epoch"]+1,state["qualified"],state["observed"]
    for epoch in range(initial,epochs+1):
        model.train()
        for bx,by in train:
            optim.zero_grad(set_to_none=True)
            loss,resid=model.training_step(bx,by,args.method)
            observed+=len(by)
            qualified+=int((resid.detach()<=1e-5).sum().item())
            if not bool((resid.detach()<=1e-5).all()):
                raise RuntimeError("Unqualified equilibrium; no holdout score.")
            loss.backward()
            optim.step()
            model.project()
        schedule.step()
        if epoch%10==0 or epoch==epochs:
            save(dict(model=model.state_dict(),optimizer=optim.state_dict(),schedule=schedule.state_dict(),
                      rng=torch.get_rng_state(),epoch=epoch,protocol=ident,qualified=qualified,observed=observed),fitting)
            print(label,epoch,flush=True)
    save(model.state_dict(),ckpt)
    obj(dict(ident,checkpoint_sha256=sha256(ckpt),qualification=qualified/observed,
             observed_row_mass=float(model.weights().abs().sum(1).max().detach())),frozen)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("fit","lock","score"))
    for k in ("upstream","data","output","protocol"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--subject",type=int,required=True);p.add_argument("--seed",type=int,required=True)
    p.add_argument("--method",choices=("ep","bp"),required=True)
    p.add_argument("--threads",type=int,default=2)
    run(p.parse_args())
