#!/usr/bin/env python3
"""Subject-paired R01→R02 window classification on the real UFOP dry release."""
import argparse, hashlib, json, subprocess
from pathlib import Path
import numpy as np
import torch
from torch import nn
from scipy.signal import butter,sosfiltfilt,welch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import confusion_matrix, cohen_kappa_score
from tc_linear_output import EquilibriumDecoder

PIN="daa38865985da2c0b0645f04c4c8f83e004019c4"
EPOCHS=100
TASKS=(6,7,8)
SEEDS=(0,)
M=("ep","bp","lda")
SUB=range(1,52)
LABELS=np.repeat(np.arange(3),12)
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def dump(f,o):
    t=f.with_suffix(".tmp");t.write_text(json.dumps(o,indent=2)+"\n");t.replace(f)
def construct():
    model=EquilibriumDecoder()
    model.classes=3
    model.rec=nn.Parameter(torch.zeros(3,3))
    model.register_buffer("offdiag",1-torch.eye(3))
    model.drive=nn.Sequential(nn.Conv2d(1,8,(1,63),padding=(0,31),bias=False),
        nn.Conv2d(8,16,(8,1),groups=8,bias=False),nn.BatchNorm2d(16),nn.ELU(),
        nn.AvgPool2d((1,25)),nn.Conv2d(16,16,(1,7),padding=(0,3),groups=4,bias=False),
        nn.ELU(),nn.AdaptiveAvgPool2d((1,4)),nn.Flatten(),nn.Linear(64,3))
    return model
def read(root,s,session):
    ans=[]; hashes={}
    sos=butter(4,[4,40],btype="bandpass",fs=250,output="sos")
    for task in TASKS:
        f=root/"data"/f"S{s:03d}"/f"S{s:03d}T{task:02d}R{session:02d}.csv"
        data=np.loadtxt(f,delimiter=",")
        assert data.shape==(8,15000) and np.isfinite(data).all(),str(f)
        segments=data.reshape(8,12,1250).transpose(1,0,2)
        ans.append(sosfiltfilt(sos,segments,axis=-1))
        hashes[f.name]=sha(f)
    return np.ascontiguousarray(np.concatenate(ans)),hashes
def powers(x):
    f,p=welch(x,fs=250,nperseg=250,axis=-1)
    return np.concatenate([np.log(np.maximum(p[:,:,(f>=lo)&(f<hi)].sum(-1),1e-16)) for lo,hi in [(4,8),(8,13),(13,20),(20,30),(30,40)]],axis=1)
def scaled(x,mu,sd):
    return torch.as_tensor(np.clip((x-mu)/sd,-8,8)[:,None],dtype=torch.float32)
def file(root,s,m):
    return root/f"S{s:03d}-{m}.pt"
def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    assert subprocess.check_output(["git","-C",a.data,"rev-parse","HEAD"],text=True).strip()==PIN
    if a.action=="lock":
        assert not(a.output/"grid.json").exists()
        assert not list(a.output.glob("S*-score.json"))
        files=[file(a.output,s,m) for s in SUB for m in ("ep","bp")]
        for s in SUB:
            q=json.loads((a.output/f"S{s:03d}-frozen.json").read_text())
            assert q["protocol"]==sha(a.protocol) and q["epochs"]==EPOCHS and q["subject"]==s
        dump(a.output/"grid.json",{"protocol":sha(a.protocol),"weights":{f.name:sha(f) for f in files}})
        return
    cfg=json.loads(a.protocol.read_text())
    assert cfg["data_commit"]==PIN and cfg["script_sha256"]==sha(Path(__file__))
    s=a.subject
    t,trainhash=read(a.data,s,1)
    ident=dict(subject=s,epochs=EPOCHS,train_files=trainhash,protocol=sha(a.protocol))
    mu=t.mean((0,2),keepdims=True);sd=t.std((0,2),keepdims=True).clip(1e-8)
    x=scaled(t,mu,sd); y=torch.tensor(LABELS)
    if a.action=="train":
        receipt=a.output/f"S{s:03d}-frozen.json"
        if receipt.exists():return
        result={}
        for m in ("ep","bp"):
            torch.manual_seed(0)
            model=construct()
            opt=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=.001)
            steps=0
            for _ in range(EPOCHS):
                model.train()
                for ids in torch.randperm(len(x)).split(12):
                    opt.zero_grad(set_to_none=True)
                    loss,resid=model.training_step(x[ids],y[ids],m)
                    assert torch.isfinite(loss) and (resid<=1e-5).all()
                    loss.backward();opt.step();model.project();steps+=1
            f=file(a.output,s,m);tmp=f.with_suffix(".tmp")
            torch.save(model.state_dict(),tmp);tmp.replace(f)
            result[m]={"sha256":sha(f),"steps":steps,"parameters":sum(p.numel() for p in model.parameters()),"row_mass":float(model.weights().abs().sum(1).max().detach())}
        dump(receipt,dict(ident,trained=result))
    else:
        grid=json.loads((a.output/"grid.json").read_text())
        assert grid["protocol"]==sha(a.protocol) and len(grid["weights"])==102
        receipt=json.loads((a.output/f"S{s:03d}-frozen.json").read_text())
        assert all(receipt[k]==v for k,v in ident.items())
        for m in ("ep","bp"):
            f=file(a.output,s,m);assert sha(f)==grid["weights"][f.name]==receipt["trained"][m]["sha256"]
        e,evalhash=read(a.data,s,2);xx=scaled(e,mu,sd)
        lda=LinearDiscriminantAnalysis(solver="lsqr",shrinkage="auto").fit(powers(t),LABELS)
        preds={"lda":lda.predict(powers(e))}
        for m in ("ep","bp"):
            model=construct()
            model.load_state_dict(torch.load(file(a.output,s,m),weights_only=True))
            model.eval()
            with torch.no_grad():
                pred=[]
                for prod in xx.split(12):
                    r,res=model.solve(model.drive(prod),model.weights())
                    assert (res<=1e-5).all()
                    pred.extend(r.argmax(1).tolist())
            preds[m]=pred
        stats={m:dict(acc=float(np.mean(np.array(p)==LABELS)),kappa=cohen_kappa_score(LABELS,p),
                          cm=confusion_matrix(LABELS,p,labels=[0,1,2]).tolist()) for m,p in preds.items()}
        dest=a.output/f"S{s:03d}-score.json";assert not dest.exists()
        dump(dest,dict(receipt,test_files=evalhash,scores=stats))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("train","lock","score"))
    for k in ("data","output","protocol"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--subject",type=int,choices=SUB,default=1)
    run(p.parse_args())
