"""OPENBLAS_NUM_THREADS=1 python -m ep_eeg.hop_audit > receipts/G1/hop_audit.jsonl"""
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from eval.scoring import score
from .hop_ep import settle

ROOT = Path(__file__).resolve().parents[1]


def transform(x, v, mode):
    if mode == 'global':
        scale = np.linalg.norm(x, axis=2).mean()
        return x/scale, v/scale
    if mode.startswith('white'):
        m = x.mean(1)
        mu = m.mean(0)
        eig, q = np.linalg.eigh(np.cov(m.T))
        mat = (q / np.sqrt(eig + .1*eig.mean())) @ q.T
        x, v = (x-mu)@mat, (v-mu)@mat
    if mode == 'white_global':
        return transform(x, v, 'global')
    return tuple(z/np.maximum(np.linalg.norm(z, axis=2, keepdims=True),1e-10)
                 for z in (x,v))


def audit(subject):
    with np.load(ROOT/'receipts/G1/features'/f'A{subject:02d}.npz') as d:
        raw, val = [d['raw_'+k].astype(float) for k in ('train','val')]
        y, labels = d['y_train'], d['y_val']
    assert np.all(np.bincount(y)==48) and np.all(np.bincount(labels)==24)
    assert np.isfinite(raw).all() and np.isfinite(val).all()
    assert len(np.unique(np.concatenate((raw,val)),axis=0))==288
    rows = []
    for mode in ('unit','global','white_unit','white_global'):
        x,v = transform(raw,val,mode)
        start = time.perf_counter()
        lda = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto').fit(x.mean(1),y)
        rows.append(dict(subject=subject,arm=mode+'_lda',seed=0,
                         train=lda.score(x.mean(1),y),**score(labels,lda.predict(v.mean(1))),
                         seconds=time.perf_counter()-start))
        for gain in ([0.,.6] if mode.endswith('unit') else [0.]):
            for seed in range(3):
                start = time.perf_counter()
                w = np.random.default_rng(seed).normal(0,.01,(66,4))
                target = np.eye(4)[y] - .25
                hits = 0
                for epoch in range(1,101):
                    h,_ = settle(x,w,gain)
                    u,p = settle(x,w,gain,.02,target,h)
                    z,n = settle(x,w,gain,-.02,target,h)
                    w += 1.5*(u.T@p/len(x)-z.T@n/len(x))/.04
                    norm = np.linalg.norm(w,2)
                    hits += int(norm > .58)
                    w /= max(1.,norm/.58)
                    if epoch in (20,100):
                        _,o = settle(v,w,gain)
                        _,tr = settle(x,w,gain)
                        rows.append(dict(subject=subject,seed=seed,arm=f'{mode}_{gain}_{epoch}',
                            train=float((tr.argmax(1)==y).mean()),hits=hits,
                            **score(labels,o.argmax(1)),seconds=time.perf_counter()-start))
    return rows


if __name__ == '__main__':
    with ProcessPoolExecutor(6) as pool:
        for group in pool.map(audit,range(1,10)):
            for row in group:
                print(json.dumps(row),flush=True)
