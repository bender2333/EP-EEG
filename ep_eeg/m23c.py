"""M23C: Laplacian shrinkage CSP on the split small lakes.

Eight bands, 64 extremal rows, the M22C sensory split, and the M21C
causal baseline. Arm 2 replaces each subwindow power with one number
from the whole trial. This file does not load an E session.
"""
from __future__ import annotations
import argparse, hashlib, json, os, time, warnings

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("MNE_DATA", "/home/ubuntu/mne_data")

import numpy as np
import cadence as cd
from cadence.learning import Learner, LearnerConfig, evenodd_neuron_model

from . import m20c as C20
from . import m20d as D
from . import m21c as C21
from . import m21e as E
from . import m22e as F
from . import m26e as L
from . import m35e as E35

U = 1500
N_SRC = 64
N_SUB = 11
BANDS8 = tuple((float(lo), float(lo + 4)) for lo in range(4, 36, 4))
M35E_MEAN = 0.683641975308642
ARM_SUB = "m23c_split_lakes_laplacian_shrinkage_csp_8band"
ARM_TRIAL = "m23c_whole_trial_logvar_split_lakes_laplacian_csp"
ARMS = (ARM_SUB, ARM_TRIAL)
OUT = D.ROOT / "receipts" / "M23C"

M35_SEEDS = [
    [0.7395833333333334, 0.5208333333333334, 0.8229166666666666, 0.625, 0.59375, 0.4375,
     0.8645833333333334, 0.7916666666666666, 0.7395833333333334],
    [0.7395833333333334, 0.5520833333333334, 0.8229166666666666, 0.6041666666666666, 0.59375,
     0.4270833333333333, 0.8645833333333334, 0.78125, 0.7395833333333334],
    [0.7604166666666666, 0.5104166666666666, 0.8229166666666666, 0.6145833333333334,
     0.5833333333333334, 0.4375, 0.875, 0.8333333333333334, 0.7604166666666666],
]
M35_SUB = [0.7465277777777778, 0.5277777777777778, 0.8229166666666666, 0.6145833333333334,
           0.5902777777777778, 0.43402777777777773, 0.8680555555555557, 0.8020833333333334,
           0.7465277777777778]
M22_SEEDS = [
    [0.7604166666666666, 0.5416666666666666, 0.78125, 0.5208333333333334, 0.6979166666666666,
     0.4270833333333333, 0.8854166666666666, 0.7708333333333334, 0.71875],
    [0.7291666666666666, 0.5625, 0.8125, 0.5104166666666666, 0.65625, 0.4166666666666667,
     0.84375, 0.7708333333333334, 0.7395833333333334],
    [0.7708333333333334, 0.59375, 0.8333333333333334, 0.5625, 0.6875, 0.4270833333333333,
     0.8645833333333334, 0.7916666666666666, 0.71875],
]
M22_SUB = [0.7534722222222222, 0.5659722222222222, 0.8090277777777778, 0.53125, 0.6805555555555555,
           0.4236111111111111, 0.8645833333333334, 0.7777777777777778, 0.7256944444444445]
M21_SEEDS = E35.M21_SEEDS
M21_SUB = E35.M21_MEAN
M32_SEEDS = E35.M32_SEEDS
M32_SUB = E35.M32_MEAN


def repeat_subwindows(trial_feat, n_sub=N_SUB):
    trial_feat = np.asarray(trial_feat, np.float64)
    if trial_feat.ndim != 2:
        raise ValueError("a trial feature is (trials, sources)")
    return np.repeat(trial_feat[:, None, :], int(n_sub), axis=1)


def trial_logpower_band(x, rows):
    """log mean-square of each spatial filter over the whole time axis."""
    x = np.asarray(x, np.float64)
    rows = np.asarray(rows, np.float64)
    parts = []
    for k in range(rows.shape[0]):
        proj = np.einsum("nct,c->nt", x, rows[k])
        parts.append(np.log(L.EPS + np.mean(proj * proj, axis=-1)))
    return np.stack(parts, axis=-1)


def whole_trial_logpower(seg, filters, bands=BANDS8):
    from eval.preprocess import subwindows
    seg = np.asarray(seg, np.float64)
    parts = []
    n_sub = None
    for b, (lo, hi) in enumerate(bands):
        x = D.bandpass(seg, lo, hi)
        if n_sub is None:
            n_sub = int(subwindows(x).shape[1])
            if n_sub != N_SUB:
                raise RuntimeError(f"expected {N_SUB} subwindows, got {n_sub}")
        parts.append(repeat_subwindows(trial_logpower_band(x, filters[b]), n_sub))
    return np.ascontiguousarray(np.concatenate(parts, axis=-1))


def _relearner(ns, pre, post, eff, path, small, big, out, eta, owners):
    n = int(max(pre.max(), post.max())) + 1
    conn = cd.Connectome.from_synapses(n, pre=pre, post=post)
    order = np.lexsort((pre, post))
    if not (np.array_equal(conn.pre, pre[order]) and np.array_equal(conn.post, post[order])):
        raise RuntimeError("synapse order does not match the connectome")
    eff, path = eff[order], path[order]
    pre, post = conn.pre, conn.post
    model = evenodd_neuron_model(np.ones(n), np.zeros(n), linear=range(ns), dt=0.5)
    lip = model.lipschitz_per_neuron(n)
    brain = cd.NeuralGraph(conn, model, efficacy=eff, bias=np.zeros(n), dense_limit=256)
    lc = LearnerConfig(
        beta=D.BETA, eta=eta, eta_bias=eta / 10, centered=True,
        free_steps=D.FREE_STEPS, nudged_steps=D.FREE_STEPS, tolerance=D.TOL,
        nudge="cross_entropy", temperature=D.TEMP, normalize=0.0, normalize_floor=1e-3,
        momentum=0.0, decay=0.0, scale_cap=1e9, qualified=True, damping=3, surprise=False,
    )
    pn = np.zeros(n, bool)
    pn[ns:] = True
    pl = np.ones(conn.synapses, bool)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lr = Learner(brain, list(out), config=lc, plastic_synapses=pl, plastic_neurons=pn, reciprocal=True)
    return {
        "lr": lr, "conn": conn, "model": model, "lip": lip, "pre": pre, "post": post,
        "path": path, "ff": (pre >= ns) & (post >= ns), "ns": ns, "n": n,
        "small": small, "big": big, "out": out, "owners": owners,
        "arm": "spatial_hier", "spec": {"spatial": True, "joint": False, "arm": "spatial_hier"},
        "eta": float(eta), "pl": pl,
    }


def halves(g):
    small = np.asarray(g["small"], int)
    return set(small[:, :2].ravel().tolist()), set(small[:, 2:].ravel().tolist())


def build_split(init_seed):
    """M22C arm 1: even sources to the first half, odd sources to the second."""
    g = C21.build_sources(init_seed, N_SRC)
    first, second = halves(g)
    if len(first) != 6 or len(second) != 6 or first & second:
        raise RuntimeError("small-lake halves are not a partition of 12")
    sense = g["path"] == D.PATHS["sense"]
    keep = np.ones(len(g["pre"]), bool)
    for i in np.flatnonzero(sense):
        src, dst = int(g["pre"][i]), int(g["post"][i])
        keep[i] = dst in (first if src % 2 == 0 else second)
    if int(keep.sum()) == len(keep):
        raise RuntimeError("split deleted nothing")
    eff = np.asarray(g["lr"].brain.efficacy, float)
    return _relearner(
        g["ns"], g["pre"][keep], g["post"][keep], eff[keep], g["path"][keep],
        g["small"], g["big"], np.asarray(g["out"], int), g["eta"], g["owners"],
    )


def pack(data, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    ytr = np.asarray(data["train"]["y"], int)
    seg_tr = E35.laplacian(np.asarray(data["train"]["seg"], np.float64))
    seg_va = E35.laplacian(np.asarray(data["val"]["seg"], np.float64))
    filters = E35.fit_extremal(seg_tr, ytr, BANDS8, reg=E35.GAMMA)
    if arm == ARM_TRIAL:
        raw_tr = whole_trial_logpower(seg_tr, filters, BANDS8)
        raw_va = whole_trial_logpower(seg_va, filters, BANDS8)
    else:
        raw_tr = C20.csp_logpower(seg_tr, filters, BANDS8)
        raw_va = C20.csp_logpower(seg_va, filters, BANDS8)
    if raw_tr.shape[-1] != N_SRC or raw_tr.shape[1] != N_SUB:
        raise RuntimeError(f"drive shape {raw_tr.shape} is not (trials, {N_SUB}, {N_SRC})")
    ztr, zva, meta = C21.causal_adapt(raw_tr, raw_va, C21.LAMBDA)
    meta = dict(meta)
    meta["bands"] = [list(b) for b in BANDS8]
    meta["reg"] = float(E35.GAMMA)
    meta["laplacian"] = True
    meta["power"] = "whole_trial" if arm == ARM_TRIAL else "subwindow"
    meta["n_sources"] = N_SRC
    return {
        "train": ztr, "val": zva, "ytrain": ytr,
        "yval": np.asarray(data["val"]["y"], int),
        "filters": filters, "standardize": meta,
    }


def prepare(subject, seed):
    init = 21000 + 100 * int(subject) + int(seed)
    g = build_split(init)
    g["leak"] = np.ones(g["n"], float)
    g["alpha"] = F.ALPHA_HALF
    return g


def _with_outlet(feats, A, ok, g):
    feats = dict(feats)
    out = np.asarray(g["out"], int)
    feats["outlet"] = D.trial_mean(A[:, :, out], ok)
    return feats


def evaluate(g, sources, y, ytr):
    sc, feats, A, ok = E.evaluate_ordered(g, sources, y, ytr)
    feats = _with_outlet(feats, A, ok, g)
    saved = g["alpha"]
    g["alpha"] = 0.0
    try:
        sc0, _, A0, ok0 = E.evaluate_ordered(g, sources, y, ytr)
    finally:
        g["alpha"] = saved
    sc["lag1_big"] = E.lag1_big(A, ok, g["big"].ravel())
    sc["lag1_big_alpha0"] = E.lag1_big(A0, ok0, g["big"].ravel())
    if sc["lag1_big"] is not None and sc["lag1_big_alpha0"] is not None:
        sc["lag1_gap"] = float(sc["lag1_big"] - sc["lag1_big_alpha0"])
    else:
        sc["lag1_gap"] = None
    sc["acc_alpha0"] = sc0["acc"]
    return sc, feats


def _jsonable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items() if k != "filters"}
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def valid_score(rec):
    return C20.valid_score(rec)


def run_job(subject, arm, seed, U=U):
    t0 = time.time()
    seal = D.seal_or_stop()
    data = D.load_t(subject)
    packed = pack(data, arm)
    g = prepare(subject, seed)
    xtr, _ = D._flat(packed, "train")
    if xtr.shape[1] != g["ns"]:
        raise RuntimeError(f"drive width {xtr.shape[1]} != sources {g['ns']}")
    sense = D.condition_sensory(g, xtr)
    cert0 = E.certificate_now(g)
    if not cert0.get("certified"):
        raise RuntimeError(f"init certificate failed for {arm}")
    if E.symmetry_gap(g) != 0.0:
        raise RuntimeError(f"init symmetry gap is not 0 for {arm}")
    log = lambda m, a=arm, s=subject, seed=seed: print(f"[{a} A{s:02d} s{seed}] {m}", flush=True)
    tr = C20.train_job(g, packed, subject, seed, U, log=log)
    wpath = OUT / "weights" / f"{arm}_A{subject:02d}_s{seed}_U{U}.npz"
    wpath.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        wpath,
        eff=np.asarray(g["lr"].brain.efficacy, float),
        bias=np.asarray(g["lr"].brain.bias, float),
        csp_filters=packed["filters"],
    )
    rec = {
        "stage": "M23C", "kind": "confirm", "arm": arm, "subject": int(subject), "seed": int(seed),
        "U": int(U), "alpha": float(g["alpha"]), "n_sources": int(g["ns"]),
        "standardize": _jsonable(packed["standardize"]),
        "csp_fit_on": "train", "csp_rows_per_class": 2, "lambda": C21.LAMBDA, "gamma": E35.GAMMA,
        "cert_init": cert0, "sense_condition": sense, "train": tr, "crashed": bool(tr["crashed"]),
        "certified_end": bool(tr["certified_end"]), "symmetry_gap": E.symmetry_gap(g),
        "weights": str(wpath.relative_to(D.ROOT)), "e_seal": seal,
    }
    if not tr["crashed"]:
        te, te_feats = evaluate(g, packed["val"], packed["yval"], packed["ytrain"])
        tr_sc, tr_feats = evaluate(g, packed["train"], packed["ytrain"], packed["ytrain"])
        pred = te.pop("pred")
        tr_sc.pop("pred", None)
        rec["train"]["checkpoints"] = list(tr["checkpoints"]) + [{
            "u": int(U), "acc": te["acc"], "kappa": te["kappa"], "settle_rate": te["settle_rate"],
            "confusion": te["confusion"], "rejected_trials": te["rejected_trials"],
        }]
        rec.update({
            "test": te, "train_score": tr_sc, "pred": pred, "y": packed["yval"].tolist(),
            "probes": D.probes(tr_feats, packed["ytrain"], te_feats, packed["yval"]),
            "data_sha256": hashlib.sha256(
                np.ascontiguousarray(packed["train"]).tobytes() + np.ascontiguousarray(packed["val"]).tobytes()
            ).hexdigest(),
        })
    from ep_eeg.m13_common import env_info, write_receipt
    rec["env"] = env_info()
    rec["wall_s"] = time.time() - t0
    rec["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    path = OUT / "confirm" / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"
    write_receipt(path, rec)
    acc = None if "test" not in rec else rec["test"]["acc"]
    log(f"DONE acc={acc} sym={rec['symmetry_gap']} -> {path}")
    _ledger(rec)
    return rec


def _ledger(rec):
    path = D.ROOT / "results.tsv"
    test = rec.get("test") or {}
    status = "crash" if rec.get("crashed") else "confirm"
    row = (f"{rec.get('env', {}).get('commit', 'unknown')}\tM23C\t{rec['arm']}\t"
           f"{test.get('kappa', float('nan')):.6f}\t{test.get('acc', float('nan')):.6f}\t"
           f"{test.get('settle_rate', float('nan')):.4f}\t{rec['seed']}\t{rec.get('wall_s', float('nan')):.1f}\t"
           f"{status}\tA{rec['subject']:02d} U={rec['U']} confirm\n")
    with path.open("a") as f:
        f.write(row)


def _load(arm, subject, seed):
    p = OUT / "confirm" / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"
    if not p.is_file():
        return None
    return json.loads(p.read_text())


def sign_flip(d):
    """Exact two-sided sign-flip. All 512 patterns, including the observed one."""
    d = np.asarray(d, float)
    if d.shape != (9,):
        raise ValueError("sign-flip is defined on nine subjects")
    obs = float(d.mean())
    count = 0
    for mask in range(1 << 9):
        signed = d.copy()
        for i in range(9):
            if mask & (1 << i):
                signed[i] = -signed[i]
        if abs(float(signed.mean())) + 1e-15 >= abs(obs):
            count += 1
    w = int((d > 1e-12).sum())
    loss = int((d < -1e-12).sum())
    return {"mean": obs, "win": w, "tie": 9 - w - loss, "loss": loss, "p": count / 512.0, "count": count}


def _nine(arm, seed):
    accs = []
    for subject in range(1, 10):
        rec = _load(arm, subject, seed)
        if rec is None or not valid_score(rec) or "test" not in rec:
            return None
        accs.append(rec["test"]["acc"])
    return accs


def _bases(seed=None):
    if seed is None:
        return {"m35e": M35_SUB, "m22c": M22_SUB, "m21c": M21_SUB, "m32e": M32_SUB}
    return {
        "m35e": M35_SEEDS[seed], "m22c": M22_SEEDS[seed],
        "m21c": M21_SEEDS[seed], "m32e": M32_SEEDS[seed],
    }


def paired(arm):
    out = {"arm": arm, "seeds": {}}
    rows = []
    for seed in (0, 1, 2):
        got = _nine(arm, seed)
        if got is None:
            out["seeds"][str(seed)] = {"ready": False}
            rows.append(None)
            continue
        got = np.asarray(got, float)
        rows.append(got)
        out["seeds"][str(seed)] = {
            "ready": True, "acc": got.tolist(), "mean": float(got.mean()),
            "versus": {name: sign_flip(got - np.asarray(vec, float)) for name, vec in _bases(seed).items()},
        }
    ready = [v for v in rows if v is not None]
    means = [float(v.mean()) for v in ready]
    out["three_seed_mean"] = None if len(means) < 3 else float(np.mean(means))
    if len(ready) == 3:
        sub = np.mean(np.stack(rows, 0), axis=0)
        versus = {name: sign_flip(sub - np.asarray(vec, float)) for name, vec in _bases().items()}
        out["subject_mean"] = {"acc": sub.tolist(), "mean": float(sub.mean()), "versus": versus}
        jobs_ok = all(_nine(arm, s) is not None for s in (0, 1, 2))
        out["crown"] = bool(
            jobs_ok
            and out["three_seed_mean"] > M35E_MEAN
            and versus["m21c"]["p"] < 0.05
        )
    else:
        out["crown"] = False
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("confirm")
    c.add_argument("--arm", required=True, choices=ARMS)
    c.add_argument("--seed", type=int, required=True)
    c.add_argument("--subject", type=int, required=True)
    p = sub.add_parser("paired")
    p.add_argument("--arm", required=True, choices=ARMS)
    a = ap.parse_args(argv)
    if a.cmd == "paired":
        print(json.dumps(paired(a.arm), indent=2))
        return
    if _load(a.arm, a.subject, a.seed):
        print("exists", a.arm, a.subject, a.seed, flush=True)
        return
    run_job(a.subject, a.arm, a.seed, U)


if __name__ == "__main__":
    main()
