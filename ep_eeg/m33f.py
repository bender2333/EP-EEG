"""M33F: a causal trial baseline on the seven-band graph, or a pre-cue rest.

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

from . import m20d as D
from . import m21e as E
from . import m22e as F
from . import m26e as L
from . import m27e as P
from . import m29e as R
from .m24e import C_SEED

LAM = 0.05
FREE_CAP = 0.90
U = 1500
GATE = 0.74
CROWN_DIFF = 0.025
ALIGN_ATOL = 1e-5
CUE = 500
BLOCK = 125
N_BLOCKS = CUE // BLOCK
ARM1 = "m33f_7band_causal_tonic_ema_u1500"
ARM2 = "m33f_7band_precue_resting_erd_u1500"
ARMS = (ARM1, ARM2)
OUT = D.ROOT / "receipts" / "M33F"

M28 = {
    0: (0.6458333333333334, 0.4270833333333333, 0.7083333333333334, 0.5208333333333334,
        0.3854166666666667, 0.3854166666666667, 0.7708333333333334, 0.75, 0.71875),
    1: (0.6041666666666666, 0.4791666666666667, 0.6875, 0.3854166666666667,
        0.3854166666666667, 0.3958333333333333, 0.75, 0.7604166666666666, 0.7083333333333334),
    2: (0.6770833333333334, 0.3854166666666667, 0.7291666666666666, 0.4479166666666667,
        0.375, 0.3854166666666667, 0.7708333333333334, 0.7604166666666666, 0.7291666666666666),
}
M29 = {
    0: (0.71875, 0.4375, 0.6770833333333334, 0.4479166666666667, 0.4895833333333333,
        0.4479166666666667, 0.7604166666666666, 0.7916666666666666, 0.71875),
    1: (0.71875, 0.5, 0.6979166666666666, 0.4479166666666667, 0.4791666666666667,
        0.4479166666666667, 0.75, 0.78125, 0.7604166666666666),
    2: (0.6875, 0.4791666666666667, 0.6666666666666666, 0.4375, 0.46875,
        0.4479166666666667, 0.75, 0.78125, 0.6979166666666666),
}
M32 = {
    0: (0.65625, 0.40625, 0.75, 0.5416666666666666, 0.4270833333333333,
        0.3958333333333333, 0.7604166666666666, 0.7916666666666666, 0.7083333333333334),
    1: (0.65625, 0.4166666666666667, 0.7708333333333334, 0.4583333333333333, 0.40625,
        0.4270833333333333, 0.7604166666666666, 0.78125, 0.6770833333333334),
    2: (0.6666666666666666, 0.3854166666666667, 0.7604166666666666, 0.4791666666666667,
        0.3958333333333333, 0.4583333333333333, 0.75, 0.8229166666666666, 0.7291666666666666),
}


def block_vector(band_sigs, start, n_blocks=N_BLOCKS, block=BLOCK):
    """Mean log-power of ``n_blocks`` contiguous windows, one vector per source."""
    parts = []
    for sig in band_sigs:
        logs = []
        for k in range(n_blocks):
            sl = np.asarray(sig[:, start + k * block:start + (k + 1) * block], float)
            if sl.shape[-1] != block:
                raise ValueError("a pre-cue block does not have 125 samples")
            car = sl - sl.mean(axis=0, keepdims=True)
            logs.append(np.log(L.EPS + np.mean(car * car, axis=-1)))
        parts.append(np.mean(logs, axis=0))
    return np.concatenate(parts)


def causal_contrast(imagery_tr, imagery_va, update_tr, update_va, lam=LAM):
    """(imagery - mu_entering_the_trial) / sigma. Mu updates from ``update`` after the trial."""
    imagery_tr = np.asarray(imagery_tr, float)
    imagery_va = np.asarray(imagery_va, float)
    update_tr = np.asarray(update_tr, float)
    update_va = np.asarray(update_va, float)
    width = imagery_tr.shape[-1]
    rows = imagery_tr.reshape(-1, width)
    std = rows.std(axis=0)
    std = np.where(std < 1e-12, 1.0, std)
    mu0 = update_tr.mean(axis=0)

    def walk(imagery, update, mu):
        if len(imagery) != len(update):
            raise ValueError("each trial needs one baseline update")
        out = np.empty_like(imagery)
        for n in range(len(imagery)):
            out[n] = (imagery[n] - mu) / std
            mu = (1.0 - lam) * mu + lam * update[n]
        return out, mu

    train, mu = walk(imagery_tr, update_tr, mu0.copy())
    val, mu = walk(imagery_va, update_va, mu)
    stats = {"mean": mu0, "std": std, "lambda": float(lam), "mu_end": mu}
    return train, val, stats


def _cleaned_runs(runs):
    from eval.preprocess import _clean, fit_preproc
    pp = fit_preproc(runs[:4])
    cleaned = []
    for eeg, eog, onsets, labels in runs:
        signal = (_clean(eeg, eog, pp.eog_coef) - pp.mean) / pp.std
        cleaned.append((signal, np.asarray(onsets, int), np.asarray(labels, int)))
    return pp, cleaned


def _imagery(cleaned, pp_unused, split_runs):
    from eval.preprocess import SEG_LEN, WIN_START
    del pp_unused
    xs, ys = [], []
    for signal, onsets, labels in split_runs:
        for onset, label in zip(onsets, labels):
            xs.append(signal[:, int(onset) + WIN_START:int(onset) + WIN_START + SEG_LEN])
            ys.append(int(label))
    return np.asarray(xs), np.asarray(ys, int)


def rest_vectors(cleaned, bands):
    rows, labels = [], []
    for signal, onsets, labs in cleaned:
        band_sigs = [D.bandpass(signal, lo, hi) for lo, hi in bands]
        for onset, label in zip(onsets, labs):
            rows.append(block_vector(band_sigs, int(onset)))
            labels.append(int(label))
    return np.asarray(rows, float), np.asarray(labels, int)


def _check_alignment(data, cleaned):
    for name, part in (("train", cleaned[:4]), ("val", cleaned[4:])):
        got, y = _imagery(part, None, part)
        cached = np.asarray(data[name]["seg"], float)
        gap = float(np.max(np.abs(got - cached))) if len(got) else 0.0
        if gap > ALIGN_ATOL or not np.array_equal(y, np.asarray(data[name]["y"], int)):
            raise RuntimeError(f"pre-cue run does not match the cached {name} segment ({gap})")


def prepare_and_pack(data, subject, seed, arm):
    bands = R.BANDS7
    raw_tr = P.logpower_raw(data["train"]["seg"], bands)
    raw_va = P.logpower_raw(data["val"]["seg"], bands)
    if arm == ARM1:
        update_tr = raw_tr.mean(axis=1)
        update_va = raw_va.mean(axis=1)
        rule = "imagery_trial_mean"
    elif arm == ARM2:
        from ep_eeg.data import _runs_T
        _pp, cleaned = _cleaned_runs(_runs_T(subject))
        _check_alignment(data, cleaned)
        update_tr, ytr = rest_vectors(cleaned[:4], bands)
        update_va, yva = rest_vectors(cleaned[4:], bands)
        if not np.array_equal(ytr, np.asarray(data["train"]["y"], int)):
            raise RuntimeError("training rest labels do not match the cached labels")
        if not np.array_equal(yva, np.asarray(data["val"]["y"], int)):
            raise RuntimeError("validation rest labels do not match the cached labels")
        rule = "precue_fixation"
    else:
        raise ValueError(arm)
    train, val, stats = causal_contrast(raw_tr, raw_va, update_tr, update_va)
    g = R.prepare(subject, seed, R.ARM_7)
    packed = {
        "train": train, "val": val,
        "ytrain": np.asarray(data["train"]["y"], int),
        "yval": np.asarray(data["val"]["y"], int),
        "standardize": {
            "mean": stats["mean"], "std": stats["std"], "eps": L.EPS,
            "bands": [list(b) for b in bands], "lambda": stats["lambda"],
            "adaptation": rule,
        },
    }
    return g, packed


def free_mass_max(g):
    eff = np.asarray(g["lr"].brain.efficacy, float)
    inc = np.bincount(g["post"], np.abs(eff) * g["lip"][g["pre"]] * g["ff"], minlength=g["n"])
    inc = inc.astype(float)
    inc[:g["ns"]] = 0.0
    return float(inc.max())


def _mark(g, packed, subject, u):
    te, te_feats, _, _ = E.evaluate_ordered(g, packed["val"], packed["yval"], packed["ytrain"])
    tr, tr_feats, _, _ = E.evaluate_ordered(g, packed["train"], packed["ytrain"], packed["ytrain"])
    probed = D.probes(tr_feats, packed["ytrain"], te_feats, packed["yval"])
    return {
        "u": int(u), "acc": te["acc"], "kappa": te["kappa"], "settle_rate": te["settle_rate"],
        "margin_mean": te["margin_mean"], "confusion": te["confusion"],
        "lda": {name: probed[name]["acc_val"] for name in ("source", "small", "big")},
    }


def run_job(subject, arm, seed, U=U, kind="screen"):
    t0 = time.time()
    seal = D.seal_or_stop()
    data = D.load_t(subject)
    g, packed = prepare_and_pack(data, subject, seed, arm)
    standardize = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in packed["standardize"].items()}
    xtr, _ = D._flat(packed, "train")
    sense = D.condition_sensory(g, xtr)
    cert0 = E.certificate_now(g)
    if not cert0.get("certified"):
        raise RuntimeError(f"init certificate failed for {arm}")
    log = lambda m, a=arm, s=subject, seed=seed: print(f"[{a} A{s:02d} s{seed}] {m}", flush=True)
    saved = P._checkpoint
    P._checkpoint = _mark
    try:
        tr = P.train_long(g, packed, subject, seed, U, log=log, checkpoints=(500, 1000))
    finally:
        P._checkpoint = saved
    wpath = OUT / "weights" / f"{arm}_A{subject:02d}_s{seed}_U{U}.npz"
    D.save_weights(g, wpath)
    mass = free_mass_max(g)
    rec = {
        "stage": "M33F", "kind": kind, "arm": arm, "subject": int(subject), "seed": int(seed),
        "U": int(U), "alpha": float(g["alpha"]), "standardize": standardize,
        "cert_init": cert0, "sense_condition": sense, "train": tr, "crashed": bool(tr["crashed"]),
        "certified_end": bool(tr["certified_end"]), "symmetry_gap": E.symmetry_gap(g),
        "free_mass_max": mass, "weights": str(wpath.relative_to(D.ROOT)), "e_seal": seal,
    }
    if not tr["crashed"]:
        te, te_feats = F.evaluate(g, packed["val"], packed["yval"], packed["ytrain"])
        tr_sc, tr_feats = F.evaluate(g, packed["train"], packed["ytrain"], packed["ytrain"])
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
            "margin_mean": te["margin_mean"], "confusion": te["confusion"],
            "lda": {name: rec["probes"][name]["acc_val"] for name in ("source", "small", "big")},
        }]
    from ep_eeg.m13_common import env_info, write_receipt
    rec["env"] = env_info()
    rec["wall_s"] = time.time() - t0
    rec["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    path = OUT / kind / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"
    write_receipt(path, rec)
    acc = None if "test" not in rec else rec["test"]["acc"]
    log(f"DONE acc={acc} mass={mass:.4g} gap={rec['symmetry_gap']:.3g} -> {path}")
    return rec


def _load(arm, subject, seed, kind):
    p = OUT / kind / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"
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
    if float(rec.get("free_mass_max", 9.0)) > FREE_CAP + 1e-8:
        return False
    return True


def screen_decision():
    report = {"line": GATE, "promote": [], "arms": {}}
    scored = []
    for arm in ARMS:
        rows, ready = [], True
        for subject in D.SCREEN:
            rec = _load(arm, subject, 0, "screen")
            if not _ok(rec):
                ready = False
                rows.append({"subject": subject, "ok": False})
                break
            rows.append({"subject": subject, "acc": rec["test"]["acc"]})
        mean = None if not ready else float(np.mean([r["acc"] for r in rows]))
        promote = bool(ready and mean >= GATE)
        report["arms"][arm] = {"ready": ready, "mean": mean, "promote": promote, "details": rows}
        if promote:
            scored.append((mean, arm))
    scored.sort(reverse=True)
    report["promote"] = [arm for _mean, arm in scored]
    path = OUT / "screen_decision.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2))
    return report


def _nine(arm, seed):
    accs = []
    for subject in range(1, 10):
        kind = "screen" if seed == 0 and subject in D.SCREEN else "confirm"
        rec = _load(arm, subject, seed, kind)
        if rec is None:
            rec = _load(arm, subject, seed, "confirm")
        if not _ok(rec):
            return None
        accs.append(rec["test"]["acc"])
    return accs


def _pack(diff):
    from scipy.stats import wilcoxon
    d = np.asarray(diff, float)
    if np.allclose(d, 0.0):
        return {"mean": 0.0, "win": 0, "tie": int(d.size), "loss": 0, "p": 1.0}
    win = int((d > 1e-12).sum())
    loss = int((d < -1e-12).sum())
    return {
        "mean": float(d.mean()), "win": win, "tie": int(d.size) - win - loss, "loss": loss,
        "p": float(wilcoxon(d, alternative="two-sided").pvalue),
    }


def _rows(table, seed):
    return np.asarray(table[seed], float)


def _subject_means(table):
    return np.mean(np.stack([_rows(table, seed) for seed in (0, 1, 2)]), axis=0)


def _c_vector(seed):
    if seed == 0:
        return np.asarray([D.C_U500[i] for i in range(1, 10)], float)
    return np.asarray(C_SEED[seed], float)


def _c_subject_means():
    return np.mean(np.stack([_c_vector(seed) for seed in (0, 1, 2)]), axis=0)


def paired(arm):
    out = {"arm": arm, "seeds": {}}
    got_seeds = []
    for seed in (0, 1, 2):
        got = _nine(arm, seed)
        if got is None:
            out["seeds"][str(seed)] = {"ready": False}
            continue
        got = np.asarray(got, float)
        got_seeds.append(got)
        out["seeds"][str(seed)] = {
            "ready": True, "acc": got.tolist(), "mean": float(got.mean()),
            "versus_m28e": _pack(got - _rows(M28, seed)),
            "versus_m29e": _pack(got - _rows(M29, seed)),
            "versus_m32f": _pack(got - _rows(M32, seed)),
            "versus_c": _pack(got - _c_vector(seed)),
        }
    if len(got_seeds) == 3:
        subj = np.mean(np.stack(got_seeds), axis=0)
        versus = {
            "versus_m28e": _pack(subj - _subject_means(M28)),
            "versus_m29e": _pack(subj - _subject_means(M29)),
            "versus_m32f": _pack(subj - _subject_means(M32)),
            "versus_c": _pack(subj - _c_subject_means()),
        }
        m28 = versus["versus_m28e"]
        out["subject_means"] = subj.tolist()
        out["three_seed_mean"] = float(subj.mean())
        out["subject_mean_tests"] = versus
        out["crown"] = bool(m28["mean"] >= CROWN_DIFF and m28["p"] < 0.05)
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
    s.add_argument("--kind", default="screen")
    sub.add_parser("decide")
    p = sub.add_parser("paired")
    p.add_argument("--arm", required=True, choices=ARMS)
    a = ap.parse_args(argv)
    if a.cmd == "decide":
        print(json.dumps(screen_decision(), indent=2))
        return
    if a.cmd == "paired":
        print(json.dumps(paired(a.arm), indent=2))
        return
    run_job(a.subject, a.arm, a.seed, kind=a.kind)


if __name__ == "__main__":
    main()
