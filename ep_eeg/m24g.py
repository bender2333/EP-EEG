"""M24G: a peak-imagery CSP window, and a phasic copy of the M21C drive.

The stored segment is already cue+0.5 s through cue+3.5 s. Arm 1 fits CSP on
the first 2 s of that segment. Arm 2 adds the within-trial difference of the
causal-EMA drive. No session is read at import.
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
from . import m21c as M
from . import m21e as E

U = 1500
PEAK_LEN = 500
ARM_WIN = "m24g_physiological_mi_window_m21c"
ARM_PH = "m24g_phasic_tonic_dual_pathway_m21c"
ARMS = (ARM_WIN, ARM_PH)
OUT = D.ROOT / "receipts" / "M24G"

# Published nine-subject accuracies, A01..A09. Frozen in reports/M24G_prereg.md.
M21C = {
    0: [0.75, 0.5833333333333334, 0.8020833333333334, 0.5416666666666666, 0.6875,
        0.4375, 0.8541666666666666, 0.7604166666666666, 0.7083333333333334],
    1: [0.7708333333333334, 0.59375, 0.7916666666666666, 0.5208333333333334, 0.6458333333333334,
        0.3854166666666667, 0.84375, 0.7395833333333334, 0.7083333333333334],
    2: [0.78125, 0.5833333333333334, 0.8020833333333334, 0.5416666666666666, 0.6770833333333334,
        0.40625, 0.8854166666666666, 0.78125, 0.7291666666666666],
}
M32E = {
    0: [0.8125, 0.4583333333333333, 0.7395833333333334, 0.46875, 0.5,
        0.4270833333333333, 0.8125, 0.7916666666666666, 0.75],
    1: [0.7916666666666666, 0.4895833333333333, 0.8020833333333334, 0.5625, 0.4270833333333333,
        0.375, 0.78125, 0.78125, 0.7083333333333334],
    2: [0.8020833333333334, 0.5, 0.7395833333333334, 0.5520833333333334, 0.4479166666666667,
        0.4479166666666667, 0.71875, 0.7708333333333334, 0.7083333333333334],
}


def fit_peak(seg, y, bands=C20.BANDS8, peak_len=PEAK_LEN):
    """M21C extremal rows, with the covariance taken on the first ``peak_len`` samples."""
    from mne.decoding import CSP
    seg = np.asarray(seg, np.float64)
    y = np.asarray(y, int)
    if seg.shape[-1] <= peak_len:
        raise ValueError("the segment is shorter than the peak-imagery window")
    filters = []
    for lo, hi in bands:
        x = D.bandpass(seg, lo, hi)[:, :, :peak_len]
        rows = []
        for c in range(4):
            yb = (y == c).astype(np.int64)
            if len(np.unique(yb)) < 2:
                raise RuntimeError(f"class {c} is missing from the training trials")
            csp = CSP(n_components=2, component_order="alternate", transform_into="csp_space", log=None)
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


def phasic_of(tonic):
    """Within-trial difference. The first subwindow of every trial is 0."""
    tonic = np.asarray(tonic, np.float64)
    out = np.zeros_like(tonic)
    out[:, 1:] = tonic[:, 1:] - tonic[:, :-1]
    return out


def _train_standardize(train, val):
    rows = np.asarray(train, np.float64).reshape(-1, train.shape[-1])
    mu = rows.mean(axis=0)
    std = rows.std(axis=0)
    std = np.where(std < 1e-12, 1.0, std)
    return (train - mu) / std, (val - mu) / std, mu, std


def pack(data, arm):
    ytr = np.asarray(data["train"]["y"], int)
    if arm == ARM_WIN:
        filters = fit_peak(data["train"]["seg"], ytr)
    elif arm == ARM_PH:
        filters = M.fit_extremal(data["train"]["seg"], ytr, C20.BANDS8)
    else:
        raise ValueError(arm)
    raw_tr = C20.csp_logpower(data["train"]["seg"], filters, C20.BANDS8)
    raw_va = C20.csp_logpower(data["val"]["seg"], filters, C20.BANDS8)
    ztr, zva, meta = M.causal_adapt(raw_tr, raw_va, M.LAMBDA)
    if arm == ARM_PH:
        ptr, pva = phasic_of(ztr), phasic_of(zva)
        ptr, pva, mu, std = _train_standardize(ptr, pva)
        ztr = np.concatenate([ztr, ptr], axis=-1)
        zva = np.concatenate([zva, pva], axis=-1)
        meta = dict(meta)
        meta["phasic_mean"] = mu
        meta["phasic_std"] = std
        meta["kind"] = "causal_ema_plus_phasic"
    if ztr.shape[-1] != (64 if arm == ARM_WIN else 128):
        raise RuntimeError(f"unexpected source width {ztr.shape[-1]}")
    return {
        "train": np.ascontiguousarray(ztr), "val": np.ascontiguousarray(zva),
        "ytrain": ytr, "yval": np.asarray(data["val"]["y"], int),
        "standardize": meta, "filters": filters,
    }


def prepare(subject, seed, arm):
    init = 21000 + 100 * int(subject) + int(seed)
    n_src = 64 if arm == ARM_WIN else 128
    g = M.build_sources(init, n_src)
    g["leak"] = np.ones(g["n"], float)
    g["alpha"] = M.F.ALPHA_HALF
    g["arm_m24"] = arm
    return g


def class_margin(means, y):
    vals = []
    for i, m in enumerate(np.asarray(means, float)):
        others = [m[k] for k in range(4) if k != int(y[i])]
        vals.append(float(m[int(y[i])] - max(others)))
    return float(np.mean(vals)) if vals else float("nan")


def _score(g, packed):
    sc, feats, A, ok = E.evaluate_ordered(g, packed["val"], packed["yval"], packed["ytrain"])
    _, tr_feats, Atr, oktr = E.evaluate_ordered(g, packed["train"], packed["ytrain"], packed["ytrain"])
    means = D.trial_mean(A[:, :, g["out"]], ok)
    tr_means = D.trial_mean(Atr[:, :, g["out"]], oktr)
    sc["class_margin"] = class_margin(means, packed["yval"])
    probes = D.probes(tr_feats, packed["ytrain"], feats, packed["yval"])
    probes["outlet"] = D.lda_probe(tr_means, packed["ytrain"], means, packed["yval"])
    return sc, probes


def _jsonable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    return obj


def run_job(subject, arm, seed):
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
    sym0 = E.symmetry_gap(g)
    if not cert0.get("certified") or sym0 != 0.0:
        raise RuntimeError(f"{arm} failed init checks sym={sym0} cert={cert0.get('certified')}")
    log = lambda m, a=arm, s=subject, seed=seed: print(f"[{a} A{s:02d} s{seed}] {m}", flush=True)
    tr = C20.train_job(g, packed, subject, seed, U, log=log)
    tr.pop("step_s", None)
    rec = {
        "stage": "M24G", "arm": arm, "subject": int(subject), "seed": int(seed), "U": U,
        "ns": int(g["ns"]), "alpha": float(g["alpha"]), "peak_len": PEAK_LEN if arm == ARM_WIN else None,
        "cert_init": cert0, "symmetry_init": sym0, "sense_condition": sense,
        "standardize": _jsonable(packed["standardize"]),
        "train": tr, "e_seal": seal, "crashed": bool(tr["crashed"]),
        "certified_end": bool(tr["certified_end"]), "symmetry_end": E.symmetry_gap(g),
        "data_sha256": hashlib.sha256(
            np.ascontiguousarray(packed["train"]).tobytes() + np.ascontiguousarray(packed["val"]).tobytes()
        ).hexdigest(),
    }
    if not tr["crashed"]:
        sc, probes = _score(g, packed)
        pred = sc.pop("pred", None)
        updates = max(int(tr["updates"]), 1)
        sc["refusal_rate"] = float(tr["refused"]) / updates
        rec.update({"test": sc, "pred": pred, "y": packed["yval"].tolist(), "probes": probes})
        print(f"[{arm} A{subject:02d} s{seed}] acc={sc['acc']:.6f} "
              f"class_margin={sc['class_margin']:.6e}", flush=True)
    from ep_eeg.m13_common import env_info, now, write_receipt
    rec["env"] = env_info()
    rec["wall_s"] = time.time() - t0
    path = OUT / f"{arm}_A{subject:02d}_s{seed}.json"
    write_receipt(path, {"finished": now(), **rec})
    return rec


def _path(arm, subject, seed):
    return OUT / f"{arm}_A{subject:02d}_s{seed}.json"


def load_job(arm, subject, seed):
    path = _path(arm, subject, seed)
    if path.exists():
        print("exists", path.name, flush=True)
        return json.loads(path.read_text())
    return run_job(subject, arm, seed)


def sign_test(a, b):
    """Two-sided exact sign test. Ties closer than 1e-12 are dropped."""
    from scipy.stats import binomtest
    d = np.asarray(a, float) - np.asarray(b, float)
    wins = int((d > 1e-12).sum())
    losses = int((d < -1e-12).sum())
    ties = int(len(d) - wins - losses)
    n = wins + losses
    p = 1.0 if n == 0 else float(binomtest(wins, n, 0.5, alternative="two-sided").pvalue)
    return {"mean_a": float(np.mean(a)), "mean_b": float(np.mean(b)), "mean_diff": float(d.mean()),
            "wins": wins, "ties": ties, "losses": losses, "p": p}


def wilcoxon_test(a, b):
    from scipy.stats import wilcoxon
    d = np.asarray(a, float) - np.asarray(b, float)
    wins = int((d > 1e-12).sum())
    losses = int((d < -1e-12).sum())
    p = 1.0 if np.allclose(d, 0) else float(wilcoxon(d, alternative="two-sided").pvalue)
    return {"mean_diff": float(d.mean()), "wins": wins, "ties": int(len(d) - wins - losses),
            "losses": losses, "p": p}


def _valid(rec):
    if rec.get("crashed") or "test" not in rec or not rec.get("certified_end"):
        return False
    if not rec.get("cert_init", {}).get("certified"):
        return False
    if rec.get("symmetry_end") != 0.0 or rec.get("symmetry_init") != 0.0:
        return False
    test = rec["test"]
    if test.get("settle_rate", 0) < 0.98:
        return False
    updates = max(int(rec.get("train", {}).get("updates", 1)), 1)
    if rec["train"].get("refused", 0) / updates > 0.02:
        return False
    return True


def _nine(arm, seed):
    acc, ok = [], True
    for subject in range(1, 10):
        rec = json.loads(_path(arm, subject, seed).read_text())
        if not _valid(rec):
            ok = False
        acc.append(rec["test"]["acc"])
    return acc, ok


def summarize(arm):
    seeds = {}
    mat = []
    all_ok = True
    for seed in (0, 1, 2):
        acc, ok = _nine(arm, seed)
        all_ok = all_ok and ok
        mat.append(acc)
        seeds[str(seed)] = {
            "acc": acc, "valid": ok,
            "vs_M21C": sign_test(acc, M21C[seed]),
            "vs_M32E": sign_test(acc, M32E[seed]),
            "wilcoxon_M21C": wilcoxon_test(acc, M21C[seed]),
            "wilcoxon_M32E": wilcoxon_test(acc, M32E[seed]),
        }
    means = np.mean(mat, axis=0)
    versus_m21 = sign_test(means, np.mean(list(M21C.values()), axis=0))
    versus_m32 = sign_test(means, np.mean(list(M32E.values()), axis=0))
    crown = bool(all_ok and versus_m21["mean_diff"] > 0 and versus_m21["p"] < 0.05)
    return {
        "arm": arm, "seeds": seeds, "all_valid": all_ok,
        "three_seed": {
            "per_subject": means.tolist(), "mean": float(means.mean()),
            "vs_M21C": versus_m21, "vs_M32E": versus_m32,
            "wilcoxon_M21C": wilcoxon_test(means, np.mean(list(M21C.values()), axis=0)),
            "wilcoxon_M32E": wilcoxon_test(means, np.mean(list(M32E.values()), axis=0)),
        },
        "crown": crown,
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    j = sub.add_parser("job")
    j.add_argument("--arm", required=True, choices=ARMS)
    j.add_argument("--subject", type=int, required=True)
    j.add_argument("--seed", type=int, required=True)
    p = sub.add_parser("paired")
    p.add_argument("--arm", required=True, choices=ARMS)
    a = ap.parse_args(argv)
    if a.cmd == "paired":
        print(json.dumps(summarize(a.arm), indent=2))
        return
    load_job(a.arm, a.subject, a.seed)


if __name__ == "__main__":
    main()
