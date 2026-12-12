"""M35E: overlapping CSP bands, and a Laplacian before shrinkage CSP.

Both arms keep the M21C causal baseline. This file does not load an E session.
"""
from __future__ import annotations
import argparse, json, os, time

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("MNE_DATA", "/workspace/mne_data")

import numpy as np

from . import m20c as C20
from . import m20d as D
from . import m21c as C21
from . import m21e as E
from . import m22e as F
from .m20d import C_U500

U = 1500
LAM = 0.05
GAMMA = 0.05
CROWN_DIFF = 0.020
# Frozen orthogonal neighbors. The same tuple as ep_eeg/m31e.py NEIGHBORS.
NEIGHBORS = (
    (3,), (2, 7), (1, 3, 8), (0, 2, 4, 9), (3, 5, 10), (4, 11), (7,),
    (6, 1, 8, 13), (7, 2, 9, 14), (8, 3, 10, 15), (9, 4, 11, 16), (10, 5, 12, 17),
    (11,), (7, 14), (13, 8, 15, 18), (14, 9, 16, 19), (15, 10, 17, 20), (16, 11),
    (14, 19), (18, 15, 20, 21), (19, 16), (19,),
)
BANDS13 = tuple((float(lo), float(lo + 4)) for lo in range(4, 30, 2))
BANDS7 = tuple((float(lo), float(lo + 4)) for lo in range(4, 32, 4))
ARM_OVER = "m35e_overlapping_13band_csp_ema"
ARM_LAP = "m35e_laplacian_prefiltered_shrinkage_csp_ema"
ARMS = (ARM_OVER, ARM_LAP)
N_SRC = {ARM_OVER: 104, ARM_LAP: 56}
OUT = D.ROOT / "receipts" / "M35E"
M21_SEEDS = [
    [0.75, 0.5833333333333334, 0.8020833333333334, 0.5416666666666666, 0.6875, 0.4375, 0.8541666666666666, 0.7604166666666666, 0.7083333333333334],
    [0.7708333333333334, 0.59375, 0.7916666666666666, 0.5208333333333334, 0.6458333333333334, 0.3854166666666667, 0.84375, 0.7395833333333334, 0.7083333333333334],
    [0.78125, 0.5833333333333334, 0.8020833333333334, 0.5416666666666666, 0.6770833333333334, 0.40625, 0.8854166666666666, 0.78125, 0.7291666666666666],
]
M21_MEAN = [0.7673611111111112, 0.5868055555555557, 0.7986111111111112, 0.5347222222222222, 0.670138888888889,
            0.40972222222222227, 0.861111111111111, 0.7604166666666666, 0.7152777777777778]
M20_SEEDS = [C21.M20C_CSP[0], C21.M20C_CSP[1], C21.M20C_CSP[2]]
M20_MEAN = [0.7361111111111112, 0.4895833333333333, 0.7604166666666666, 0.4201388888888889, 0.6354166666666666,
            0.3645833333333333, 0.8680555555555557, 0.6979166666666666, 0.7604166666666666]
M32_SEEDS = [
    [0.8125, 0.4583333333333333, 0.7395833333333334, 0.46875, 0.5, 0.4270833333333333, 0.8125, 0.7916666666666666, 0.75],
    [0.7916666666666666, 0.4895833333333333, 0.8020833333333334, 0.5625, 0.4270833333333333, 0.375, 0.78125, 0.78125, 0.7083333333333334],
    [0.8020833333333334, 0.5, 0.7395833333333334, 0.5520833333333334, 0.4479166666666667, 0.4479166666666667, 0.71875, 0.7708333333333334, 0.7083333333333334],
]
M32_MEAN = [0.8020833333333334, 0.48263888888888884, 0.7604166666666666, 0.5277777777777778, 0.4583333333333333,
            0.4166666666666667, 0.7708333333333334, 0.78125, 0.7222222222222223]
M31_SEEDS = [C21.M31E[0], C21.M31E[1], C21.M31E[2]]
M31_MEAN = [0.7673611111111112, 0.45486111111111116, 0.7777777777777778, 0.4895833333333333, 0.4305555555555555,
            0.4166666666666667, 0.7361111111111112, 0.78125, 0.6597222222222222]
C_SEEDS = [
    [C_U500[s] for s in range(1, 10)],
    [0.25, 0.25, 0.2916666666666667, 0.25, 0.25, 0.2916666666666667, 0.25, 0.3645833333333333, 0.4270833333333333],
    [0.4479166666666667, 0.25, 0.3854166666666667, 0.25, 0.25, 0.2916666666666667, 0.34375, 0.5104166666666666, 0.4166666666666667],
]
C_MEAN = [0.3819444444444445, 0.25, 0.3333333333333333, 0.25, 0.25, 0.28125, 0.28125, 0.4895833333333333, 0.4270833333333333]


def laplacian(seg):
    """(n, 22, time) -> same shape. Each lead minus the mean of its frozen neighbors."""
    seg = np.asarray(seg, np.float64)
    if seg.shape[1] != 22 or len(NEIGHBORS) != 22:
        raise ValueError("the Laplacian is defined on the 22 EEG leads")
    out = np.empty_like(seg)
    for i, nbrs in enumerate(NEIGHBORS):
        out[:, i] = seg[:, i] - seg[:, list(nbrs)].mean(axis=1)
    return out


def fit_extremal(seg, y, bands, reg=None):
    """Both alternate-CSP rows per class per band. Training trials only."""
    from mne.decoding import CSP
    seg = np.asarray(seg, np.float64)
    y = np.asarray(y, int)
    if len(seg) != len(y):
        raise ValueError("CSP fit needs one label per training trial")
    filters = []
    for lo, hi in bands:
        x = D.bandpass(seg, lo, hi)
        rows = []
        for c in range(4):
            yb = (y == c).astype(np.int64)
            if len(np.unique(yb)) < 2:
                raise RuntimeError(f"class {c} is missing from the training trials")
            csp = CSP(n_components=2, reg=reg, component_order="alternate", transform_into="csp_space", log=None)
            csp.fit(x, yb)
            w = np.asarray(csp.filters_, float)
            if w.shape[0] < 2:
                raise RuntimeError("alternate CSP returned fewer than two rows")
            rows.append(w[0].copy())
            rows.append(w[1].copy())
        filters.append(np.stack(rows, 0))
    out = np.stack(filters, 0)
    if out.shape[1] != 8:
        raise RuntimeError(f"expected 8 filters per band, got {out.shape[1]}")
    return out


def _spec(arm):
    if arm == ARM_OVER:
        return BANDS13, None, False
    if arm == ARM_LAP:
        return BANDS7, GAMMA, True
    raise ValueError(arm)


def pack(data, arm):
    bands, reg, use_lap = _spec(arm)
    ytr = np.asarray(data["train"]["y"], int)
    seg_tr = np.asarray(data["train"]["seg"], np.float64)
    seg_va = np.asarray(data["val"]["seg"], np.float64)
    if use_lap:
        seg_tr = laplacian(seg_tr)
        seg_va = laplacian(seg_va)
    filters = fit_extremal(seg_tr, ytr, bands, reg=reg)
    raw_tr = C20.csp_logpower(seg_tr, filters, bands)
    raw_va = C20.csp_logpower(seg_va, filters, bands)
    if raw_tr.shape[-1] != N_SRC[arm]:
        raise RuntimeError(f"expected {N_SRC[arm]} sources, got {raw_tr.shape[-1]}")
    ztr, zva, meta = C21.causal_adapt(raw_tr, raw_va, LAM)
    meta = dict(meta)
    meta["bands"] = [list(b) for b in bands]
    meta["reg"] = None if reg is None else float(reg)
    meta["laplacian"] = bool(use_lap)
    meta["n_sources"] = int(N_SRC[arm])
    return {
        "train": ztr, "val": zva, "ytrain": ytr,
        "yval": np.asarray(data["val"]["y"], int),
        "filters": filters, "standardize": meta,
    }


def prepare(subject, seed, arm):
    init = 21000 + 100 * int(subject) + int(seed)
    g = C21.build_sources(init, N_SRC[arm])
    g["leak"] = np.ones(g["n"], float)
    g["alpha"] = F.ALPHA_HALF
    g["arm_m22"] = arm
    g["arm_m35"] = arm
    return g


def _jsonable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def valid_score(rec):
    if rec.get("crashed") or not rec.get("certified_end"):
        return False
    if not rec.get("cert_init", {}).get("certified", False):
        return False
    if rec.get("symmetry_gap") != 0.0:
        return False
    test = rec.get("test") or {}
    if test.get("settle_rate", 0) < 0.98:
        return False
    updates = max(int(rec.get("train", {}).get("updates", 1)), 1)
    if rec.get("train", {}).get("refused", 0) / updates > 0.02:
        return False
    return True


def run_job(subject, arm, seed, U=U, kind="confirm"):
    import hashlib
    t0 = time.time()
    seal = D.seal_or_stop()
    data = D.load_t(subject)
    packed = pack(data, arm)
    g = prepare(subject, seed, arm)
    xtr, _ = D._flat(packed, "train")
    if xtr.shape[1] != g["ns"]:
        raise RuntimeError(f"drive width {xtr.shape[1]} != sources {g['ns']}")
    sense = D.condition_sensory(g, xtr)
    cert0 = E.certificate_now(g)
    if not cert0.get("certified"):
        raise RuntimeError(f"init certificate failed for {arm}")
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
        "stage": "M35E", "kind": kind, "arm": arm, "subject": int(subject), "seed": int(seed),
        "U": int(U), "alpha": float(g["alpha"]), "n_sources": int(g["ns"]),
        "standardize": _jsonable(packed["standardize"]),
        "cert_init": cert0, "sense_condition": sense, "train": tr, "crashed": bool(tr["crashed"]),
        "certified_end": bool(tr["certified_end"]), "symmetry_gap": E.symmetry_gap(g),
        "weights": str(wpath.relative_to(D.ROOT)), "e_seal": seal,
    }
    if not tr["crashed"]:
        te, te_feats = F.evaluate(g, packed["val"], packed["yval"], packed["ytrain"])
        tr_sc, tr_feats = F.evaluate(g, packed["train"], packed["ytrain"], packed["ytrain"])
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
    path = OUT / kind / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"
    write_receipt(path, rec)
    acc = None if "test" not in rec else rec["test"]["acc"]
    log(f"DONE acc={acc} -> {path}")
    _ledger(rec)
    return rec


def _ledger(rec):
    path = D.ROOT / "results.tsv"
    test = rec.get("test") or {}
    status = "crash" if rec.get("crashed") else "confirm"
    row = (f"{rec.get('env', {}).get('commit', 'unknown')}\tM35E\t{rec['arm']}\t"
           f"{test.get('kappa', float('nan')):.6f}\t{test.get('acc', float('nan')):.6f}\t"
           f"{test.get('settle_rate', float('nan')):.4f}\t{rec['seed']}\t{rec.get('wall_s', float('nan')):.1f}\t"
           f"{status}\tA{rec['subject']:02d} U={rec['U']} {rec['kind']}\n")
    with path.open("a") as f:
        f.write(row)


def _load(arm, subject, seed):
    p = OUT / "confirm" / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"
    if not p.is_file():
        return None
    return json.loads(p.read_text())


def _nine(arm, seed):
    accs = []
    for subject in range(1, 10):
        rec = _load(arm, subject, seed)
        if rec is None or not valid_score(rec) or "test" not in rec:
            return None
        accs.append(rec["test"]["acc"])
    return accs


def _subject_means(arm):
    rows = []
    for seed in (0, 1, 2):
        got = _nine(arm, seed)
        if got is None:
            return None
        rows.append(got)
    return np.mean(np.asarray(rows, float), axis=0)


def _pack(d):
    from scipy.stats import wilcoxon
    d = np.asarray(d, float)
    if np.allclose(d, 0):
        return {"mean": 0.0, "win": 0, "tie": 9, "loss": 0, "p": 1.0}
    w = int((d > 1e-12).sum())
    loss = int((d < -1e-12).sum())
    return {"mean": float(d.mean()), "win": w, "tie": 9 - w - loss, "loss": loss,
            "p": float(wilcoxon(d, alternative="two-sided").pvalue)}


def _versus(diff, table):
    return {name: _pack(diff - np.asarray(vec)) for name, vec in table.items()}


def _tables(seed=None):
    if seed is None:
        return {"m21": M21_MEAN, "m20": M20_MEAN, "m32": M32_MEAN, "m31": M31_MEAN, "c": C_MEAN}
    return {
        "m21": M21_SEEDS[seed], "m20": M20_SEEDS[seed], "m32": M32_SEEDS[seed],
        "m31": M31_SEEDS[seed], "c": C_SEEDS[seed],
    }


def paired(arm):
    out = {"arm": arm, "seeds": {}, "crown": False}
    for seed in (0, 1, 2):
        got = _nine(arm, seed)
        if got is None:
            out["seeds"][str(seed)] = None
            continue
        diff = np.asarray(got, float)
        out["seeds"][str(seed)] = {"acc": got, "mean": float(diff.mean()), "versus": _versus(diff, _tables(seed))}
    means = _subject_means(arm)
    if means is None:
        out["three_seed"] = {"ready": False}
        return out
    versus = _versus(means, _tables())
    out["three_seed"] = {"ready": True, "per_subject": means.tolist(), "mean": float(means.mean()), "versus": versus}
    m21 = versus["m21"]
    out["crown"] = bool(m21["mean"] >= CROWN_DIFF and m21["p"] < 0.05)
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
    run_job(a.subject, a.arm, a.seed, kind="confirm")


if __name__ == "__main__":
    main()
