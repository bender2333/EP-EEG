"""M36F: log-Euclidean class prototypes, alone or beside the Laplacian CSP.

This file does not load an E session.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("MNE_DATA", "/workspace/mne_data")

import numpy as np

from . import m20c as C20
from . import m20d as D
from . import m21c as C21
from . import m21e as E
from . import m22e as F
from . import m27e as P
from . import m35e as R

LAM = 0.05
GAMMA = 0.05
U = 1500
FREE_CAP = 0.90
M35_MEAN = 0.683641975308642
ARM1 = "m36f_riemannian_geodesic_prototypes_8band"
ARM2 = "m36f_riemannian_connectivity_plus_laplacian_csp"
ARMS = (ARM1, ARM2)
OUT = D.ROOT / "receipts" / "M36F"
BANDS8 = tuple((float(lo), float(lo + 4)) for lo in range(4, 36, 4))
N_SRC = {ARM1: 32, ARM2: 88}


def shrink(cov, gamma=GAMMA):
    cov = np.asarray(cov, float)
    n = cov.shape[-1]
    trace = np.trace(cov, axis1=-2, axis2=-1)
    eye = np.eye(n)
    return (1.0 - gamma) * cov + gamma * (trace / n)[..., None, None] * eye


def sym_log(matrices):
    values, vectors = np.linalg.eigh(np.asarray(matrices, float))
    if np.any(values <= 0.0):
        raise RuntimeError("a covariance eigenvalue is not positive")
    scaled = vectors * np.log(values)[..., None, :]
    return scaled @ np.swapaxes(vectors, -1, -2)


def frobenius_distance(log_query, log_proto):
    """||log C - log C_bar||_F. ``log_proto`` is (classes, n, n)."""
    diff = np.asarray(log_query)[..., None, :, :] - np.asarray(log_proto)
    return np.sqrt(np.sum(diff * diff, axis=(-2, -1)))


def shrunk_logs(seg, bands):
    from eval.preprocess import subwindows
    seg = np.asarray(seg, float)
    logs = []
    for lo, hi in bands:
        sw = subwindows(D.bandpass(seg, lo, hi))
        sw = sw - sw.mean(axis=2, keepdims=True)
        cov = np.einsum("abct,abdt->abcd", sw, sw) / 124.0
        logs.append(sym_log(shrink(cov, GAMMA)))
    return logs


def class_prototypes(log_tr, y):
    y = np.asarray(y, int)
    protos = []
    for c in range(4):
        block = log_tr[y == c]
        if len(block) == 0:
            raise RuntimeError(f"class {c} is missing from the training trials")
        protos.append(block.reshape(-1, block.shape[-1], block.shape[-1]).mean(axis=0))
    return np.stack(protos, 0)


def riemann_raw(train_seg, val_seg, ytrain, bands=BANDS8):
    train_logs = shrunk_logs(train_seg, bands)
    val_logs = shrunk_logs(val_seg, bands)
    tr_parts, va_parts = [], []
    y = np.asarray(ytrain, int)
    for tr, va in zip(train_logs, val_logs):
        proto = class_prototypes(tr, y)
        tr_parts.append(-frobenius_distance(tr, proto))
        va_parts.append(-frobenius_distance(va, proto))
    return np.concatenate(tr_parts, axis=-1), np.concatenate(va_parts, axis=-1)


def csp_raw(data):
    ytr = np.asarray(data["train"]["y"], int)
    seg_tr = R.laplacian(np.asarray(data["train"]["seg"], np.float64))
    seg_va = R.laplacian(np.asarray(data["val"]["seg"], np.float64))
    filters = R.fit_extremal(seg_tr, ytr, R.BANDS7, reg=R.GAMMA)
    return (C20.csp_logpower(seg_tr, filters, R.BANDS7),
            C20.csp_logpower(seg_va, filters, R.BANDS7))


def prepare_and_pack(data, subject, seed, arm):
    ytr = np.asarray(data["train"]["y"], int)
    raw_tr, raw_va = riemann_raw(data["train"]["seg"], data["val"]["seg"], ytr)
    if arm == ARM2:
        csp_tr, csp_va = csp_raw(data)
        raw_tr = np.concatenate([raw_tr, csp_tr], axis=-1)
        raw_va = np.concatenate([raw_va, csp_va], axis=-1)
    elif arm != ARM1:
        raise ValueError(arm)
    if raw_tr.shape[-1] != N_SRC[arm]:
        raise RuntimeError(f"expected {N_SRC[arm]} sources, got {raw_tr.shape[-1]}")
    ztr, zva, meta = C21.causal_adapt(raw_tr, raw_va, LAM)
    meta = dict(meta)
    meta["bands"] = [list(b) for b in BANDS8]
    meta["gamma"] = GAMMA
    meta["distance"] = "log_euclidean_frobenius"
    meta["n_sources"] = int(N_SRC[arm])
    meta["csp"] = arm == ARM2
    packed = {
        "train": ztr, "val": zva, "ytrain": ytr,
        "yval": np.asarray(data["val"]["y"], int),
        "standardize": meta,
    }
    init = 21000 + 100 * int(subject) + int(seed)
    g = C21.build_sources(init, N_SRC[arm])
    g["leak"] = np.ones(g["n"], float)
    g["alpha"] = F.ALPHA_HALF
    g["arm_m36"] = arm
    return g, packed


def free_mass_max(g):
    eff = np.asarray(g["lr"].brain.efficacy, float)
    inc = np.bincount(g["post"], np.abs(eff) * g["lip"][g["pre"]] * g["ff"], minlength=g["n"])
    inc = inc.astype(float)
    inc[:g["ns"]] = 0.0
    return float(inc.max())


def _score(g, sources, y, ytr):
    sc, feats, A, ok = E.evaluate_ordered(g, sources, y, ytr)
    feats = dict(feats)
    feats["outlet"] = D.trial_mean(A[:, :, g["out"]], ok)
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


def run_job(subject, arm, seed, U=U, kind="confirm"):
    t0 = time.time()
    seal = D.seal_or_stop()
    data = D.load_t(subject)
    g, packed = prepare_and_pack(data, subject, seed, arm)
    standardize = _jsonable(packed["standardize"])
    xtr, _ = D._flat(packed, "train")
    sense = D.condition_sensory(g, xtr)
    cert0 = E.certificate_now(g)
    if not cert0.get("certified"):
        raise RuntimeError(f"init certificate failed for {arm}")
    log = lambda m, a=arm, s=subject, seed=seed: print(f"[{a} A{s:02d} s{seed}] {m}", flush=True)
    tr = P.train_long(g, packed, subject, seed, U, log=log, checkpoints=(500, 1000))
    wpath = OUT / "weights" / f"{arm}_A{subject:02d}_s{seed}_U{U}.npz"
    D.save_weights(g, wpath)
    mass = free_mass_max(g)
    rec = {
        "stage": "M36F", "kind": kind, "arm": arm, "subject": int(subject), "seed": int(seed),
        "U": int(U), "alpha": float(g["alpha"]), "ns": int(g["ns"]), "standardize": standardize,
        "cert_init": cert0, "sense_condition": sense, "train": tr, "crashed": bool(tr["crashed"]),
        "certified_end": bool(tr["certified_end"]), "symmetry_gap": E.symmetry_gap(g),
        "free_mass_max": mass, "weights": str(wpath.relative_to(D.ROOT)), "e_seal": seal,
    }
    if not tr["crashed"]:
        te, te_feats = _score(g, packed["val"], packed["yval"], packed["ytrain"])
        tr_sc, tr_feats = _score(g, packed["train"], packed["ytrain"], packed["ytrain"])
        pred = te.pop("pred")
        tr_sc.pop("pred", None)
        rec.update({
            "test": te, "train_score": tr_sc, "pred": pred, "y": packed["yval"].tolist(),
            "probes": D.probes(tr_feats, packed["ytrain"], te_feats, packed["yval"]),
            "data_sha256": hashlib.sha256(
                np.ascontiguousarray(packed["train"]).tobytes() + np.ascontiguousarray(packed["val"]).tobytes()
            ).hexdigest(),
        })
        rec["train"]["checkpoints"] = list(tr["checkpoints"]) + [{
            "u": int(U), "acc": te["acc"], "kappa": te["kappa"], "settle_rate": te["settle_rate"],
            "margin_mean": te["margin_mean"],
        }]
    from ep_eeg.m13_common import env_info, write_receipt
    rec["env"] = env_info()
    rec["wall_s"] = time.time() - t0
    rec["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    path = OUT / kind / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"
    write_receipt(path, rec)
    acc = None if "test" not in rec else rec["test"]["acc"]
    log(f"DONE acc={acc} mass={mass:.4g} gap={rec['symmetry_gap']:.3g} ns={g['ns']} -> {path}")
    return rec


def _jsonable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def _load(arm, subject, seed):
    p = OUT / "confirm" / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"
    if not p.is_file():
        return None
    return json.loads(p.read_text())


def _ok(rec):
    if rec is None or rec.get("crashed") or "test" not in rec:
        return False
    if not rec.get("cert_init", {}).get("certified") or not rec.get("certified_end"):
        return False
    if abs(float(rec.get("symmetry_gap", 1.0))) > 1e-12:
        return False
    if rec["test"].get("settle_rate", 0) < 1.0 or rec["train"].get("refused", 1):
        return False
    if float(rec.get("free_mass_max", 9.0)) > FREE_CAP + 1e-8:
        return False
    return True


def _nine(arm, seed):
    accs = []
    for subject in range(1, 10):
        rec = _load(arm, subject, seed)
        if not _ok(rec):
            return None
        accs.append(rec["test"]["acc"])
    return accs


def sign_flip(diff):
    """Two-sided exact sign-flip test of the mean. 512 patterns when there are 9 differences."""
    d = np.asarray(diff, float).copy()
    d[np.abs(d) <= 1e-12] = 0.0
    n = int(d.size)
    obs = abs(float(d.mean()))
    count = 0
    total = 1 << n
    for mask in range(total):
        signed = d.copy()
        for i in range(n):
            if mask & (1 << i):
                signed[i] = -signed[i]
        if abs(float(signed.mean())) + 1e-15 >= obs:
            count += 1
    return {"mean": float(np.asarray(diff, float).mean()), "p": count / total,
            "win": int((d > 0).sum()), "tie": int((d == 0).sum()), "loss": int((d < 0).sum())}


def _subject_means(rows):
    return np.mean(np.stack(rows), axis=0)


def _m35(seed):
    return (
        (0.7395833333333334, 0.5208333333333334, 0.8229166666666666, 0.625, 0.59375, 0.4375,
         0.8645833333333334, 0.7916666666666666, 0.7395833333333334),
        (0.7395833333333334, 0.5520833333333334, 0.8229166666666666, 0.6041666666666666, 0.59375,
         0.4270833333333333, 0.8645833333333334, 0.78125, 0.7395833333333334),
        (0.7604166666666666, 0.5104166666666666, 0.8229166666666666, 0.6145833333333334,
         0.5833333333333334, 0.4375, 0.875, 0.8333333333333334, 0.7604166666666666),
    )[seed]


def _m21(seed):
    return np.asarray(R.M21_SEEDS[seed], float)


def _m32(seed):
    return np.asarray(R.M32_SEEDS[seed], float)


def paired(arm):
    out = {"arm": arm, "seeds": {}}
    got = []
    for seed in (0, 1, 2):
        acc = _nine(arm, seed)
        if acc is None:
            out["seeds"][str(seed)] = {"ready": False}
            continue
        acc = np.asarray(acc, float)
        got.append(acc)
        out["seeds"][str(seed)] = {
            "ready": True, "acc": acc.tolist(), "mean": float(acc.mean()),
            "versus_m35e": sign_flip(acc - np.asarray(_m35(seed), float)),
            "versus_m21c": sign_flip(acc - _m21(seed)),
            "versus_m32e": sign_flip(acc - _m32(seed)),
        }
    if len(got) == 3:
        subj = _subject_means(got)
        versus = {
            "versus_m35e": sign_flip(subj - _subject_means([np.asarray(_m35(s), float) for s in (0, 1, 2)])),
            "versus_m21c": sign_flip(subj - _subject_means([_m21(s) for s in (0, 1, 2)])),
            "versus_m32e": sign_flip(subj - _subject_means([_m32(s) for s in (0, 1, 2)])),
        }
        out["subject_means"] = subj.tolist()
        out["three_seed_mean"] = float(subj.mean())
        out["subject_mean_tests"] = versus
        certs = all(_ok(_load(arm, subject, seed)) for seed in (0, 1, 2) for subject in range(1, 10))
        out["certificates"] = bool(certs)
        out["crown"] = bool(
            out["three_seed_mean"] > M35_MEAN
            and versus["versus_m21c"]["p"] < 0.05
            and certs
        )
    path = OUT / f"paired_{arm}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("run")
    s.add_argument("--arm", required=True, choices=ARMS)
    s.add_argument("--subject", type=int, required=True)
    s.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("paired")
    p.add_argument("--arm", required=True, choices=ARMS)
    a = ap.parse_args(argv)
    if a.cmd == "paired":
        print(json.dumps(paired(a.arm), indent=2))
        return
    run_job(a.subject, a.arm, a.seed)


if __name__ == "__main__":
    main()
