#!/usr/bin/env python3
"""Chronological predict→reveal→update replay on real BCI IV-2a."""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import cohen_kappa_score, confusion_matrix
from numpy.core.multiarray import scalar
from baseline import load_session,fit_scaler,scale_x,sha256,git_sha
from final_ep import PP, UPSTREAM
from tc_linear_output import EquilibriumDecoder,TCFormerDrive

METHODS=["none","bp","ep"]
BUDGETS=[2,5,10]
LRS=[0.005,0.02,0.08]
CAP_NS=25_000_000
TRI=torch.triu_indices(4,4,1)
I,J=TRI
MASK=torch.stack([torch.zeros(4,4).index_put((torch.tensor([i,j]),torch.tensor([j,i])),torch.ones(2)) for i,j in zip(I,J)])

def state(v):
    return torch.einsum("k,kij->ij",v[:6],MASK),v[6:]

def update(model,method,v,d,free,label,lr):
    base=v.detach().requires_grad_()
    w,b=state(base)
    y=torch.tensor([label])
    if method=="ep":
        beta=.02
        yhot=F.one_hot(y,4).to(d)
        with torch.no_grad():
            plus,rp=model.solve(d+b,w,initial=free,y=yhot,beta=beta)
            minus,rm=model.solve(d+b,w,initial=free,y=yhot,beta=-beta)
            if max(rp.item(),rm.item())>1e-5:
                return v,False
        loss=(model.energy(plus,d+b,w)-model.energy(minus,d+b,w))/(2*beta)
    else:
        logits,r=model.solve(d+b,w)
        if r.item()>1e-5: return v,False
        loss=F.cross_entropy(logits,y)
    new=v-lr*torch.autograd.grad(loss,base)[0]
    maxrow=state(new)[0].abs().sum(1).max().clamp_min(1e-12)
    return torch.cat((new[:6]*(.25/maxrow).clamp(max=1),new[6:].clamp(-2,2))).detach(),True

def replay(model,drives,y,v,method,budget,lr):
    pred=[]; lat=[]; misses=0; refused=0; nupd=0
    for i in range(len(drives)):
        d=drives[i:i+1]
        with torch.no_grad():
            w,b=state(v)
            f,r=model.solve(d+b,w)
            assert r.item()<=1e-5
            pred.append(int(f.argmax()))
        if i<budget:
            # Label is revealed only after the prediction above.
            label=int(y[i])
            if method!="none":
                before=time.perf_counter_ns()
                cand,ok=update(model,method,v,d,f,label,lr)
                took=time.perf_counter_ns()-before
                lat.append(took/1e6)
                refused+=not ok
                misses+=took>CAP_NS
                if ok and took<=CAP_NS:
                    v=cand
                    nupd+=1
    def stats(lo,hi):
        ys=y[lo:hi]
        h=pred[lo:hi]
        return dict(n=len(ys),acc=float(np.mean(ys==h)),kappa=float(cohen_kappa_score(ys,h)),confusion=confusion_matrix(ys,h,labels=[0,1,2,3]).tolist())
    return dict(post10=stats(10,len(y)),early=stats(10,48),late=stats(48,len(y)),full=stats(0,len(y)),nupd=nupd,misses=misses,refused=refused,update_ms=lat)

def run(args):
    import mne
    mne.set_log_level("WARNING")
    torch.set_num_threads(2)
    cfg=json.loads(args.protocol.read_text())
    assert sha256(Path(__file__))==cfg["script_sha256"]
    assert git_sha(args.upstream)==UPSTREAM
    s=args.subject
    t=args.data/f"A{s:02d}T.mat"
    assert sha256(t)==cfg["data_sha"][t.name]
    model=EquilibriumDecoder()
    model.drive=TCFormerDrive(args.upstream,0,None)
    if args.stage=="tune":
        initial=args.offline/f"t-screen-native-ep-A{s:02d}-s0-e150.pt"
        receipt=initial.with_suffix(".json")
        assert json.loads(receipt.read_text())["checkpoint_sha256"]==sha256(initial)
        xx,yy=load_session(t,PP,range(4,6))
        xt,_=load_session(t,PP,range(4))
        options=LRS
    else:
        initial=args.final/f"frozen-ep-A{s:02d}-s0.pt"
        receipt=initial.with_suffix(".json")
        prior=json.loads(receipt.read_text())
        assert prior["checkpoint_sha256"]==sha256(initial)
        assert json.loads((args.final/"grid-frozen.json").read_text())["checkpoints"][initial.stem]==sha256(initial)
        chosen=json.loads(args.lock.read_text())
        assert chosen["protocol_sha256"]==sha256(args.protocol) and len(chosen["tune"])==9
        for i,digest in enumerate(chosen["tune"],1):
            assert sha256(args.output/f"tune-A{i:02d}.json")==digest
        options=[chosen["lr"]]
        e=args.data/f"A{s:02d}E.mat"
        assert sha256(e)==cfg["data_sha"][e.name]
        xx,yy=load_session(e,PP,range(6))
        xt,_=load_session(t,PP,range(6))
    with torch.serialization.safe_globals([scalar,np.dtype,type(np.dtype("float64")),type(np.dtype("float32"))]):
        model.load_state_dict(torch.load(initial,weights_only=True,map_location="cpu"))
    model.eval()
    xs=scale_x(fit_scaler(xt),xx)
    # No session-wide E fitting or adaptation in encoder; each input is processed alone.
    with torch.no_grad():
        drives=torch.cat([model.drive(torch.as_tensor(q[None],dtype=torch.float32)) for q in xs])
        v=torch.cat((model.weights()[I,J],torch.zeros(4)))
    # Warm up update kernels on a training-session trial, not on future evaluation labels.
    with torch.no_grad():
        d=model.drive(torch.as_tensor(scale_x(fit_scaler(xt),xt[:1]),dtype=torch.float32))
    w,b=state(v)
    f,_=model.solve(d+b,w)
    for m in ("ep","bp"):
        update(model,m,v,d,f.detach(),0,.02)
    results={}
    for lr in options:
        results[str(lr)]={}
        for budget in BUDGETS:
            results[str(lr)][str(budget)]={m:replay(model,drives,yy,v,m,budget,lr) for m in METHODS}
    if args.stage=="eval":
        assert abs(results[str(options[0])]["10"]["none"]["full"]["acc"]-prior["accuracy"])<1e-12
    result=dict(subject=s,stage=args.stage,protocol_sha256=sha256(args.protocol),checkpoint_sha256=sha256(initial),
                input_sha256=sha256(t if args.stage=="tune" else e),results=results)
    p=args.output/f"{args.stage}-A{s:02d}.json"; tmp=p.with_suffix(".tmp")
    assert not p.exists()
    tmp.write_text(json.dumps(result,indent=2)+"\n");tmp.replace(p)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("tune","eval"))
    for k in ("upstream","data","offline","final","output","protocol","lock"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--subject",type=int,choices=range(1,10),required=True)
    run(p.parse_args())
