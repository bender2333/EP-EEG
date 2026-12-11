"""M37F: a 4-48 Hz prefilter with two extra gamma bands, and PhysionetMI.

This file does not load a BCI IV-2a E session.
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
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score

from . import m20c as C20
from . import m20d as D
from . import m21c as C21
from . import m21e as E
from . import m22e as F
from .m35e import fit_extremal, laplacian
from .m36e import (
    GAMMA, LAM, RHO_CAP, _jsonable, _outlet_lda, _train_wta, apply_wta, free_row_mass,
)
from .m37e import DECAY, phasic_of, _train_standardize

U = 1500
WIDE = (4.0, 48.0)
BANDS10 = tuple((float(lo), float(lo + 4)) for lo in range(4, 44, 4))
BANDS8 = C20.BANDS8
ARM1 = "m37f_unclipped_10band_phasic_wta"
ARM2 = "m37f_physionet_m37e_arch"
ARMS = (ARM1, ARM2)
N_SRC = {ARM1: 160, ARM2: 128}
OUT = D.ROOT / "receipts" / "M37F"
M37_LINE = 0.7102623456790123
M37_SEEDS = [
    (0.7395833333333334, 0.5104166666666666, 0.8541666666666666, 0.59375, 0.6979166666666666,
     0.5208333333333334, 0.8645833333333334, 0.78125, 0.8333333333333334),
    (0.7604166666666666, 0.5104166666666666, 0.8645833333333334, 0.5833333333333334,
     0.6979166666666666, 0.5, 0.8541666666666666, 0.7916666666666666, 0.84375),
    (0.7604166666666666, 0.53125, 0.84375, 0.5729166666666666, 0.6875, 0.4895833333333333,
     0.8958333333333334, 0.7916666666666666, 0.8020833333333334),
]
IV2A_NAMES = (
    "Fz", "FC3", "FC1", "FCz", "FC2", "FC4", "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP3", "CP1", "CPz", "CP2", "CP4", "P1", "Pz", "P2", "POz",
)
PHYS_TRAIN_RUNS = (4, 6, 8, 10)
PHYS_VAL_RUNS = (12, 14)
PHYS_LABELS = ("left_hand", "right_hand", "feet", "hands")


def load_iv2a_wide(subject):
    from ep_eeg.data import _runs_T
    from eval.preprocess import epochs, fit_preproc
    runs = _runs_T(int(subject))
    pp = fit_preproc(runs[:4], band=WIDE)
    if getattr(pp, "band", None) != WIDE:
        raise RuntimeError("the wide prefilter was not stored")
    seg_tr, ytr = epochs(runs[:4], pp)
    seg_va, yva = epochs(runs[4:], pp)
    return {"train": {"seg": seg_tr, "y": ytr}, "val": {"seg": seg_va, "y": yva}}


def pack_phasic(data, bands):
    ytr = np.asarray(data["train"]["y"], int)
    seg_tr = np.asarray(data["train"]["seg"], np.float64)
    seg_va = np.asarray(data["val"]["seg"], np.float64)
    filters = fit_extremal(laplacian(seg_tr), ytr, bands, reg=GAMMA)
    raw_tr = C20.csp_logpower(laplacian(seg_tr), filters, bands)
    raw_va = C20.csp_logpower(laplacian(seg_va), filters, bands)
    ztr, zva, meta = C21.causal_adapt(raw_tr, raw_va, LAM)
    ptr, pva = phasic_of(ztr), phasic_of(zva)
    ptr, pva, mu, std = _train_standardize(ptr, pva)
    meta = dict(meta)
    meta["bands"] = [list(b) for b in bands]
    meta["reg"] = GAMMA
    meta["phasic_mean"] = mu
    meta["phasic_std"] = std
    meta["kind"] = "causal_ema_plus_phasic"
    meta["prefilter"] = list(WIDE)
    train = np.ascontiguousarray(np.concatenate([ztr, ptr], axis=-1))
    val = np.ascontiguousarray(np.concatenate([zva, pva], axis=-1))
    return {
        "train": train, "val": val, "ytrain": ytr,
        "yval": np.asarray(data["val"]["y"], int),
        "filters": filters, "standardize": meta,
    }


def prepare(subject, seed, n_src):
    from dataclasses import replace
    init = 21000 + 100 * int(subject) + int(seed)
    g = apply_wta(C21.build_sources(init, int(n_src)))
    g["leak"] = np.ones(g["n"], float)
    g["alpha"] = F.ALPHA_HALF
    g["lr"].config = replace(g["lr"].config, decay=DECAY)
    return g


def _physionet_raw(subject, run):
    from moabb.datasets import PhysionetMI
    ds = PhysionetMI(imagined=True, executed=False, subjects=[int(subject)])
    return ds._load_one_run(int(subject), int(run))


def _epoch_physionet(raw, run):
    from scipy.signal import resample_poly, sosfiltfilt
    from eval.preprocess import SEG_LEN, band_sos
    names = list(raw.ch_names)
    missing = [c for c in IV2A_NAMES if c not in names]
    if missing:
        raise RuntimeError(f"PhysionetMI is missing {missing}")
    picks = [names.index(c) for c in IV2A_NAMES]
    eeg = raw.get_data(picks=picks) * 1e6
    eeg = resample_poly(eeg, 25, 16, axis=-1)
    eeg = eeg - eeg.mean(axis=1, keepdims=True)
    eeg = sosfiltfilt(band_sos(WIDE), eeg, axis=-1)
    hand = int(run) in (4, 8, 12)
    label_of = {"T1": "left_hand" if hand else "hands", "T2": "right_hand" if hand else "feet"}
    xs, ys = [], []
    for onset, _dur, desc in zip(raw.annotations.onset, raw.annotations.duration, raw.annotations.description):
        desc = label_of.get(str(desc), str(desc))
        if desc not in PHYS_LABELS:
            continue
        # Annotation times stay in seconds. The resampled series is 250 Hz.
        start = int(round(float(onset) * 250.0))
        stop = start + SEG_LEN
        if start < 0 or stop > eeg.shape[1]:
            continue
        xs.append(eeg[:, start:stop])
        ys.append(PHYS_LABELS.index(desc))
    if not xs:
        raise RuntimeError("PhysionetMI run produced no imagery trials")
    return np.stack(xs), np.asarray(ys, int)


def load_physionet(subject):
    parts = {4: [], 6: [], 8: [], 10: [], 12: [], 14: []}
    for run in PHYS_TRAIN_RUNS + PHYS_VAL_RUNS:
        seg, y = _epoch_physionet(_physionet_raw(subject, run), run)
        parts[run] = (seg, y)
    def cat(runs):
        return np.concatenate([parts[r][0] for r in runs]), np.concatenate([parts[r][1] for r in runs])
    seg_tr, ytr = cat(PHYS_TRAIN_RUNS)
    seg_va, yva = cat(PHYS_VAL_RUNS)
    # Train-only per-channel z-score. No EOG regression on this montage.
    mu = seg_tr.mean(axis=(0, 2), keepdims=True)
    std = seg_tr.std(axis=(0, 2), keepdims=True)
    std = np.where(std < 1e-12, 1.0, std)
    return {
        "train": {"seg": (seg_tr - mu) / std, "y": ytr},
        "val": {"seg": (seg_va - mu) / std, "y": yva},
    }


def trial_vectors(packed, split):
    x = np.asarray(packed[split], float)
    return x.mean(axis=1), np.asarray(packed["y" + split], int)


def lda_accuracy(packed):
    xtr, ytr = trial_vectors(packed, "train")
    xva, yva = trial_vectors(packed, "val")
    clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    clf.fit(xtr, ytr)
    pred = clf.predict(xva)
    return float(accuracy_score(yva, pred)), pred.tolist()


def run_job(subject, arm, seed, U=U):
    t0 = time.time()
    seal = D.seal_or_stop()
    if arm == ARM1:
        data = load_iv2a_wide(subject)
        bands = BANDS10
        kind = "iv2a"
    elif arm == ARM2:
        data = load_physionet(subject)
        bands = BANDS8
        kind = "physionet"
    else:
        raise ValueError(arm)
    packed = pack_phasic(data, bands)
    g = prepare(subject, seed, N_SRC[arm])
    xtr, _ = D._flat(packed, "train")
    if xtr.shape[1] != g["ns"]:
        raise RuntimeError(f"drive width {xtr.shape[1]} != sources {g['ns']}")
    if float(g["lr"].config.decay) != DECAY:
        raise RuntimeError("decay was not set")
    sense = D.condition_sensory(g, xtr)
    cert0 = E.certificate_now(g)
    sym0 = E.symmetry_gap(g)
    rho0 = free_row_mass(g)
    if not cert0.get("certified") or abs(sym0) > 1e-12 or rho0 > RHO_CAP + 1e-8:
        raise RuntimeError(f"init checks failed rho={rho0} sym={sym0}")
    log = lambda m, a=arm, s=subject, seed=seed: print(f"[{a} S{s:02d} s{seed}] {m}", flush=True)
    tr = _train_wta(g, packed, subject, seed, U, log)
    lda_acc, lda_pred = lda_accuracy(packed)
    wpath = OUT / "weights" / f"{arm}_S{subject:02d}_s{seed}_U{U}.npz"
    wpath.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        wpath, eff=np.asarray(g["lr"].brain.efficacy, float),
        bias=np.asarray(g["lr"].brain.bias, float),
    )
    rec = {
        "stage": "M37F", "kind": kind, "arm": arm, "subject": int(subject), "seed": int(seed),
        "U": int(U), "alpha": float(g["alpha"]), "n_sources": int(g["ns"]),
        "decay": float(g["lr"].config.decay), "corpus": kind,
        "standardize": _jsonable(packed["standardize"]),
        "cert_init": cert0, "symmetry_init": sym0, "row_mass_init": rho0,
        "sense_condition": sense, "train": tr, "crashed": bool(tr["crashed"]),
        "certified_end": bool(tr["certified_end"]), "symmetry_gap": E.symmetry_gap(g),
        "weights": str(wpath.relative_to(D.ROOT)), "e_seal": seal,
        "lda_acc": lda_acc,
    }
    if not tr["crashed"]:
        te, _ = F.evaluate(g, packed["val"], packed["yval"], packed["ytrain"])
        tr_sc, _ = F.evaluate(g, packed["train"], packed["ytrain"], packed["ytrain"])
        probes = _outlet_lda(g, packed)
        pred = te.pop("pred")
        tr_sc.pop("pred", None)
        rec["train"]["checkpoints"] = list(tr["checkpoints"]) + [{
            "u": int(U), "acc": te["acc"], "kappa": te["kappa"], "settle_rate": te["settle_rate"],
            "confusion": te["confusion"],
        }]
        rec.update({
            "test": te, "train_score": tr_sc, "pred": pred, "y": packed["yval"].tolist(),
            "probes": probes, "lda_pred": lda_pred,
            "data_sha256": hashlib.sha256(
                np.ascontiguousarray(packed["train"]).tobytes() + np.ascontiguousarray(packed["val"]).tobytes()
            ).hexdigest(),
        })
    from ep_eeg.m13_common import env_info, write_receipt
    rec["env"] = env_info()
    rec["wall_s"] = time.time() - t0
    rec["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    path = OUT / kind / f"{arm}_S{subject:02d}_s{seed}_U{U}.json"
    write_receipt(path, rec)
    acc = None if "test" not in rec else rec["test"]["acc"]
    log(f"DONE acc={acc} lda={lda_acc} -> {path}")
    return rec


def _load(arm, subject, seed, kind):
    p = OUT / kind / f"{arm}_S{subject:02d}_s{seed}_U{U}.json"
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
    if rec["test"].get("settle_rate", 0) < 1.0 or int(rec.get("train", {}).get("refused", 1)) != 0:
        return False
    if float(rec.get("row_mass_init", 9.0)) > RHO_CAP + 1e-8:
        return False
    return True


def sign_flip(diff):
    from .m36e import sign_flip as flip
    return flip(np.asarray(diff, float))


def paired_iv2a(arm=ARM1):
    out = {"arm": arm, "seeds": {}}
    rows = []
    for seed in (0, 1, 2):
        acc = []
        for subject in range(1, 10):
            rec = _load(arm, subject, seed, "iv2a")
            if not _ok(rec):
                out["seeds"][str(seed)] = {"ready": False}
                acc = None
                break
            acc.append(rec["test"]["acc"])
        if acc is None:
            continue
        acc = np.asarray(acc, float)
        rows.append(acc)
        base = np.asarray(M37_SEEDS[seed], float)
        out["seeds"][str(seed)] = {
            "ready": True, "acc": acc.tolist(), "mean": float(acc.mean()),
            "versus_m37e": sign_flip(acc - base),
        }
    if len(rows) == 3:
        subj = np.mean(np.stack(rows), axis=0)
        base = np.mean(np.stack([np.asarray(v, float) for v in M37_SEEDS]), axis=0)
        versus = sign_flip(subj - base)
        out["subject_means"] = subj.tolist()
        out["three_seed_mean"] = float(subj.mean())
        out["versus_m37e"] = versus
        out["certificates"] = True
        out["crown"] = bool(out["three_seed_mean"] > M37_LINE and versus["p"] < 0.05)
    path = OUT / "paired_iv2a.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    return out


def paired_physionet(arm=ARM2):
    out = {"arm": arm, "seeds": {}}
    ep_rows, lda_rows = [], []
    for seed in (0, 1, 2):
        ep, lda = [], []
        ready = True
        for subject in range(1, 10):
            rec = _load(arm, subject, seed, "physionet")
            if not _ok(rec):
                ready = False
                break
            ep.append(rec["test"]["acc"])
            lda.append(rec["lda_acc"])
        if not ready:
            out["seeds"][str(seed)] = {"ready": False}
            continue
        ep, lda = np.asarray(ep, float), np.asarray(lda, float)
        ep_rows.append(ep)
        lda_rows.append(lda)
        out["seeds"][str(seed)] = {
            "ready": True, "acc": ep.tolist(), "lda": lda.tolist(),
            "mean": float(ep.mean()), "lda_mean": float(lda.mean()),
            "versus_lda": sign_flip(ep - lda),
        }
    if len(ep_rows) == 3:
        ep = np.mean(np.stack(ep_rows), axis=0)
        lda = np.mean(np.stack(lda_rows), axis=0)
        out["subject_means"] = ep.tolist()
        out["lda_subject_means"] = lda.tolist()
        out["three_seed_mean"] = float(ep.mean())
        out["lda_mean"] = float(lda.mean())
        out["versus_lda"] = sign_flip(ep - lda)
        out["certificates"] = True
    path = OUT / "paired_physionet.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("run")
    c.add_argument("--arm", required=True, choices=ARMS)
    c.add_argument("--subject", type=int, required=True)
    c.add_argument("--seed", type=int, default=0)
    sub.add_parser("paired-iv2a")
    sub.add_parser("paired-physionet")
    a = ap.parse_args(argv)
    if a.cmd == "paired-iv2a":
        print(json.dumps(paired_iv2a(), indent=2))
        return
    if a.cmd == "paired-physionet":
        print(json.dumps(paired_physionet(), indent=2))
        return
    kind = "iv2a" if a.arm == ARM1 else "physionet"
    if _load(a.arm, a.subject, a.seed, kind):
        print("exists", a.arm, a.subject, a.seed, flush=True)
        return
    run_job(a.subject, a.arm, a.seed)


if __name__ == "__main__":
    main()
