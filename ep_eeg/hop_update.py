"""Controlled update-only experiment on the unchanged G1 window vectors."""
import json
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from eval.scoring import score
from .hop_ep import settle
from .hop_audit import ROOT, transform


def run(subject):
    with np.load(ROOT/'receipts/G1/features'/f'A{subject:02d}.npz') as data:
        x,v = transform(data['raw_train'].astype(float),data['raw_val'].astype(float),'unit')
        y,labels = data['y_train'],data['y_val']
    m = x.mean(1)
    cov = m.T@m/len(x)
    scale = cov.trace()/len(cov)
    pre = scale*np.linalg.inv(cov+.1*scale*np.eye(len(cov)))
    rows = []
    for gain in (0.,.6):
        for seed in range(3):
            for shuffled in (False,True):
                start = time.perf_counter()
                w = np.random.default_rng(seed).normal(0,.01,(66,4))
                train = np.random.default_rng(seed+100*subject).permutation(y) if shuffled else y
                target = np.eye(4)[train]-.25
                for epoch in range(20):
                    h,o = settle(x,w,gain)
                    u,p = settle(x,w,gain,.02,target,h)
                    z,n = settle(x,w,gain,-.02,target,h)
                    delta = (u.T@p-z.T@n)/(.04*len(x))
                    if epoch == 0:
                        # Check descent against the free-phase objective, before projection.
                        def loss(weight):
                            return .5*np.sum((settle(x,weight,gain)[1]-target)**2)/len(x)
                        direction = delta/np.linalg.norm(delta)
                        ratio = (loss(w-.001*direction)-loss(w+.001*direction))/(.002*np.linalg.norm(delta))
                        assert abs(ratio-1)<.01
                        assert np.allclose(settle(x[:,::-1],w,gain)[1],o)
                    w += 1.5*(pre@delta)
                    w /= max(1.,np.linalg.norm(w,2)/.58)
                _,out = settle(v,w,gain)
                rows.append(dict(subject=subject,seed=seed,gain=gain,shuffled=shuffled,
                                 gradient_ratio=ratio,seconds=time.perf_counter()-start,
                                 **score(labels,out.argmax(1))))
    return rows


if __name__ == '__main__':
    with ProcessPoolExecutor(6) as pool:
        for group in pool.map(run,range(1,10)):
            for row in group:
                print(json.dumps(row))
