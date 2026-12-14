"""Paired G1 Track-2 pilot. Run OPENBLAS_NUM_THREADS=1 python -m ep_eeg.hop_ep
Hypothesis: state-dependent retrieval improves mean validation kappa.
Energy = (||h||²+||o||²)/2 - h.W.o - R(h) + beta*||o-y||²/2.
R is logsumexp(gain*Xh)/gain, or mean(X).h at gain zero.
Only W is learned. Unit window vectors bound the retrieval Jacobian.
"""
import json
import time
from pathlib import Path
import numpy as np
from eval.scoring import score


def settle(x, w, gain, beta=0., target=0., initial=None):
    h = x.mean(1) if initial is None else initial
    for _ in range(100):
        o = (h @ w + beta * target) / (1 + beta)
        if gain:
            a = np.exp(gain * (x @ h[..., None]))
            memory = (a.swapaxes(1, 2) @ x)[:, 0] / a.sum(1)
        else:
            memory = x.mean(1)
        new = memory + o @ w.T
        if np.max(np.abs(new-h)) < 1e-7:
            return h, o
        h = new
    raise RuntimeError("fixed point failed")


def trial(subject, seed, gain):
    start = time.perf_counter()
    path = Path(__file__).resolve().parents[1]/'receipts'/'G1'/'features'
    with np.load(path/f'A{subject:02d}.npz') as data:
        x, v = [data['raw_'+p].astype(float) for p in ('train','val')]
        y, labels = data['y_train'], data['y_val']
    assert x.shape == (192,11,66) and v.shape == (96,11,66)
    for z in (x,v):
        z /= np.maximum(np.linalg.norm(z,axis=2,keepdims=True),1e-10)
    w = np.random.default_rng(seed).normal(0,.01,(66,4))
    target = np.eye(4)[y] - .25
    for epoch in range(20):
        h, _ = settle(x,w,gain)
        def correlation(beta):
            u, o = settle(x,w,gain,beta,target,h)
            return u.T @ o / len(x)
        w += 1.5*(correlation(.02)-correlation(-.02))/.04
        w /= max(1.,np.linalg.norm(w,2)/.58)
    _, out = settle(v,w,gain)
    return dict(subject=subject,seed=seed,gain=gain,seconds=time.perf_counter()-start,
                **score(labels,out.argmax(1)))


if __name__ == '__main__':
    for seed in range(3):
        for subject in range(1,10):
            for gain in (0., .6):
                print(json.dumps(trial(subject,seed,gain)),flush=True)
