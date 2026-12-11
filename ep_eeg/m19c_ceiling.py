"""M19C block 0: frozen filter-bank ceilings. T session only. No EP training."""
from __future__ import annotations

import os

os.environ.setdefault("MNE_DATA", "/home/ubuntu/mne_data")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import argparse
from pathlib import Path

import numpy as np

from ep_eeg.m19c_common import FB8, FBCSP3, MUBETA, SCREEN

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "receipts" / "M19C" / "ceiling"
VAR_FLOOR = 1e-12
CAR = np.eye(22) - 1.0 / 22.0


def seal_or_stop():
    from ep_eeg.m13_common import e_seal
    seal = e_seal()
    if seal["matches"]:
        raise RuntimeError(f"E files present during an M19C ceiling run: {seal['matches'][:3]}")
    return seal


def _bandpass(seg, lo, hi):
    from scipy.signal import butter, sosfiltfilt
    sos = butter(4, [lo, min(hi, 124.0)], btype="band", fs=250.0, output="sos")
    return sosfiltfilt(sos, np.asarray(seg, np.float64), axis=-1)


def _csp_filters(seg, y, n_components):
    from mne.decoding import CSP
    n = min(int(n_components), seg.shape[1], seg.shape[0] - 1)
    if n < 2:
        raise RuntimeError(f"CSP asked for {n_components} on shape {seg.shape}")
    if n % 2:
        n -= 1
    csp = CSP(n_components=n, log=True).fit(seg, y)
    # filters_ is the full channel matrix; transform keeps the first n_components rows.
    return np.asarray(csp.filters_, float)[:n]


def _project(seg, filters):
    return np.einsum("fc,nct->nft", np.asarray(filters, float), np.asarray(seg, np.float64))


def _features(proj):
    from eval.preprocess import SUB_STARTS, WIN_LEN
    trial = np.mean(proj ** 2, axis=-1)
    parts = [proj[:, :, s:s + WIN_LEN] for s in SUB_STARTS]
    sub = np.stack([np.mean(p ** 2, axis=-1) for p in parts], axis=0)
    sub_mean = sub.mean(0)
    return {
        "trial_pow": trial,
        "trial_log": np.log(np.maximum(trial, VAR_FLOOR)),
        "sub_pow": sub_mean,
        "sub_log": np.log(np.maximum(sub, VAR_FLOOR)).mean(0),
    }


def _score(train, test, ytr, yte):
    from ep_eeg.m14_probe import lda_scores
    return lda_scores(train, ytr, test, yte)


def _prepare(seg, band):
    if band is None:
        return seg
    return _bandpass(seg, band[0], band[1])


def one_subject(subject):
    from ep_eeg.baselines import fbcsp
    from ep_eeg.data import load_subject
    raw = load_subject(subject)
    seg_tr = np.asarray(raw["train"]["seg"], np.float64)
    seg_te = np.asarray(raw["val"]["seg"], np.float64)
    ytr = np.asarray(raw["train"]["y"])
    yte = np.asarray(raw["val"]["y"])
    prob, _, _ = fbcsp(raw["train"], raw["val"], seed=0)
    pred = prob.argmax(-1).ravel()
    from sklearn.metrics import accuracy_score, cohen_kappa_score
    mi8 = {"acc": float(accuracy_score(yte, pred)), "kappa": float(cohen_kappa_score(yte, pred)), "n": int(len(yte))}
    banks = {"wide": [None], "bb": [(8.0, 30.0)], "mubeta": list(MUBETA), "fb8": list(FB8)}
    spatial = {"car": None, "csp4": 4, "csp22": 22}
    reps = {}
    cache = {}
    for bank, bands in banks.items():
        reps[bank] = {}
        for kind, n_comp in spatial.items():
            try:
                cols_tr, cols_te = [], []
                n_filters = 0
                for band in bands:
                    key = (band, kind)
                    if key not in cache:
                        xtr, xte = _prepare(seg_tr, band), _prepare(seg_te, band)
                        filters = CAR if kind == "car" else _csp_filters(xtr, ytr, n_comp)
                        cache[key] = (filters, xtr, xte)
                    filters, xtr, xte = cache[key]
                    n_filters += int(filters.shape[0])
                    cols_tr.append(_features(_project(xtr, filters)))
                    cols_te.append(_features(_project(xte, filters)))
                block = {"n_filters": n_filters}
                for feat in cols_tr[0]:
                    ftr = np.hstack([c[feat] for c in cols_tr])
                    fte = np.hstack([c[feat] for c in cols_te])
                    block[feat] = _score(ftr, fte, ytr, yte)
                reps[bank][kind] = block
            except Exception as exc:
                reps[bank][kind] = {"error": f"{type(exc).__name__}: {exc}"}
    return {"stage": "M19C", "block": "ceiling", "subject": subject, "split": "val",
            "exploratory": False, "fbcsp_mi8": mi8, "reps": reps,
            "fbcsp3_reference": list(FBCSP3)}


def _mean_rows(rows):
    """Average every acc/kappa leaf across subjects. Integers such as filter counts are dropped."""
    skip = {"n_filters", "n", "stage", "block", "subject", "split", "exploratory", "fbcsp3_reference"}

    def walk(items):
        first = items[0]
        if not isinstance(first, dict):
            raise TypeError(type(first))
        if "acc_val" in first:
            return {k: float(np.mean([d[k] for d in items]))
                    for k in ("acc_val", "kappa_val", "acc_train", "kappa_train")}
        if "acc" in first and "kappa" in first and "reps" not in first:
            return {k: float(np.mean([d[k] for d in items])) for k in ("acc", "kappa")}
        out = {}
        for key in first:
            if key in skip:
                continue
            child = [d[key] for d in items]
            if isinstance(child[0], dict):
                out[key] = walk(child)
        return out

    return walk(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", nargs="+", type=int, default=list(SCREEN))
    a = ap.parse_args(argv)
    seal = seal_or_stop()
    from ep_eeg.m13_common import write_receipt
    rows = []
    for subject in a.subjects:
        path = OUT / f"A{subject:02d}.json"
        if path.exists():
            print("exists", path.name, flush=True)
            import json
            rows.append(json.loads(path.read_text()))
            continue
        rec = one_subject(subject)
        rec["e_seal"] = seal
        write_receipt(path, rec)
        mi = rec["fbcsp_mi8"]
        ref = {1: FBCSP3[0], 3: FBCSP3[1], 8: FBCSP3[2]}
        if subject in ref and abs(mi["acc"] - ref[subject]) > 1e-9:
            raise RuntimeError(f"A{subject:02d} FBCSP {mi['acc']} != published {ref[subject]}")
        wide = rec["reps"]["wide"]["car"].get("sub_pow", {}).get("acc_val")
        fb = rec["reps"]["fb8"]["csp4"].get("trial_log", {}).get("acc_val")
        print(f"A{subject:02d} fbcsp {mi['acc']:.6f} wide-car-subpow {wide} fb8-csp4-log {fb}", flush=True)
        rows.append(rec)
    if rows:
        summary = {"stage": "M19C", "block": "ceiling", "subjects": [r["subject"] for r in rows],
                   "exploratory": False, "mean": _mean_rows(rows)}
        write_receipt(OUT / "summary.json", summary)
        print("wrote", OUT / "summary.json", flush=True)


if __name__ == "__main__":
    main()
