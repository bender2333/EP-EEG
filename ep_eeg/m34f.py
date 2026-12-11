"""M34F: a slower big-lake carry, or a single-trial pre-cue ERD, on the dual graph.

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
from .m31e import ARM_DUAL as M31_DUAL
from .m31e import features_of, laplacian, pack_for as pack31, prepare as prepare31
from .m32e import C_SEEDS, M28_SEEDS, M31_SEEDS
FREE_CAP = 0.90
U = 500
SCREEN_BASE = 0.78125
GATE = SCREEN_BASE + 1.0 / 96.0
CROWN_DIFF = 0.025
ALIGN_ATOL = 1e-5
CUE = 500
BLOCK = 125
N_BLOCKS = CUE // BLOCK
ALPHA_SLOW = float(np.exp(-1.0 / 8.0))
ARM1 = "m34f_slow_biglake_persistence_u500"
ARM2 = "m34f_single_trial_precue_erd_u500"
ARMS = (ARM1, ARM2)
OUT = D.ROOT / "receipts" / "M34F"
DUAL = (
    (0.8125, 0.4583333333333333, 0.7395833333333334, 0.46875, 0.5, 0.4270833333333333,
     0.8125, 0.7916666666666666, 0.75),
    (0.7916666666666666, 0.4895833333333333, 0.8020833333333334, 0.5625, 0.4270833333333333,
     0.375, 0.78125, 0.78125, 0.7083333333333334),
    (0.8020833333333334, 0.5, 0.7395833333333334, 0.5520833333333334, 0.4479166666666667,
     0.4479166666666667, 0.71875, 0.7708333333333334, 0.7083333333333334),
)
M20C = (
    (0.7395833333333334, 0.4895833333333333, 0.7604166666666666, 0.40625, 0.625,
     0.3229166666666667, 0.875, 0.6979166666666666, 0.7604166666666666),
    (0.7291666666666666, 0.4895833333333333, 0.7708333333333334, 0.4166666666666667,
     0.6354166666666666, 0.3854166666666667, 0.8645833333333334, 0.6979166666666666,
     0.7604166666666666),
    (0.7395833333333334, 0.4895833333333333, 0.75, 0.4375, 0.6458333333333334,
     0.3854166666666667, 0.8645833333333334, 0.6979166666666666, 0.7604166666666666),
)


def mean_block_power(sig, start, car, n_blocks=N_BLOCKS, block=BLOCK):
    """Mean of the per-block mean squares. ``car`` removes the channel mean inside a block."""
    powers = []
    for k in range(n_blocks):
        sl = np.asarray(sig[:, start + k * block:start + (k + 1) * block], float)
        if sl.shape[-1] != block:
            raise ValueError("a pre-cue block does not have 125 samples")
        if car:
            sl = sl - sl.mean(axis=0, keepdims=True)
        powers.append(np.mean(sl * sl, axis=-1))
    return np.mean(powers, axis=0)


def erd(imagery_log, rest_log):
    """log(eps + P_subwin) - log(eps + P_precue). Both arguments are already logs."""
    imagery_log = np.asarray(imagery_log, float)
    rest_log = np.asarray(rest_log, float)
    if imagery_log.shape[-1] != rest_log.shape[-1] or imagery_log.shape[0] != rest_log.shape[0]:
        raise ValueError("the pre-cue vector does not match the imagery trials")
    return imagery_log - rest_log[:, None, :]


def _cleaned(subject):
    from ep_eeg.data import _runs_T
    from eval.preprocess import _clean, fit_preproc
    runs = _runs_T(subject)
    pp = fit_preproc(runs[:4])
    cleaned = []
    for eeg, eog, onsets, labels in runs:
        signal = (_clean(eeg, eog, pp.eog_coef) - pp.mean) / pp.std
        cleaned.append((signal, np.asarray(onsets, int), np.asarray(labels, int)))
    return cleaned


def _imagery_slice(part):
    from eval.preprocess import SEG_LEN, WIN_START
    xs, ys = [], []
    for signal, onsets, labels in part:
        for onset, label in zip(onsets, labels):
            xs.append(signal[:, int(onset) + WIN_START:int(onset) + WIN_START + SEG_LEN])
            ys.append(int(label))
    return np.asarray(xs), np.asarray(ys, int)


def _check_alignment(data, cleaned):
    for name, part in (("train", cleaned[:4]), ("val", cleaned[4:])):
        got, y = _imagery_slice(part)
        gap = float(np.max(np.abs(got - np.asarray(data[name]["seg"], float))))
        if gap > ALIGN_ATOL or not np.array_equal(y, np.asarray(data[name]["y"], int)):
            raise RuntimeError(f"pre-cue run does not match the cached {name} segment ({gap})")


def rest_log_dual(cleaned, bands):
    rows, labels = [], []
    for signal, onsets, labs in cleaned:
        car_bands = [D.bandpass(signal, lo, hi) for lo, hi in bands]
        lap_signal = laplacian(signal[None, ...])[0]
        lap_bands = [D.bandpass(lap_signal, lo, hi) for lo, hi in bands]
        for onset, label in zip(onsets, labs):
            car = [np.log(L.EPS + mean_block_power(sig, int(onset), True)) for sig in car_bands]
            lap = [np.log(L.EPS + mean_block_power(sig, int(onset), False)) for sig in lap_bands]
            rows.append(np.concatenate(car + lap))
            labels.append(int(label))
    return np.asarray(rows, float), np.asarray(labels, int)


def prepare_and_pack(data, subject, seed, arm):
    g = prepare31(subject, seed, M31_DUAL)
    if arm == ARM1:
        g["alpha"] = ALPHA_SLOW
        packed = pack31(data, M31_DUAL)
        packed = dict(packed)
        packed["standardize"] = dict(packed["standardize"])
        packed["standardize"]["alpha"] = ALPHA_SLOW
    elif arm == ARM2:
        from .m29e import BANDS7
        cleaned = _cleaned(subject)
        _check_alignment(data, cleaned)
        rest_tr, ytr = rest_log_dual(cleaned[:4], BANDS7)
        rest_va, yva = rest_log_dual(cleaned[4:], BANDS7)
        if not np.array_equal(ytr, np.asarray(data["train"]["y"], int)):
            raise RuntimeError("training rest labels do not match the cached labels")
        if not np.array_equal(yva, np.asarray(data["val"]["y"], int)):
            raise RuntimeError("validation rest labels do not match the cached labels")
        img_tr = features_of(data["train"]["seg"], M31_DUAL)
        img_va = features_of(data["val"]["seg"], M31_DUAL)
        packed = {
            "train": erd(img_tr, rest_tr), "val": erd(img_va, rest_va),
            "ytrain": np.asarray(data["train"]["y"], int),
            "yval": np.asarray(data["val"]["y"], int),
            "standardize": {
                "eps": L.EPS, "bands": [list(b) for b in BANDS7],
                "adaptation": "single_trial_precue", "alpha": float(g["alpha"]),
            },
        }
    else:
        raise ValueError(arm)
    g["arm_m34"] = arm
    return g, packed


def free_mass_max(g):
    eff = np.asarray(g["lr"].brain.efficacy, float)
    inc = np.bincount(g["post"], np.abs(eff) * g["lip"][g["pre"]] * g["ff"], minlength=g["n"])
    inc = inc.astype(float)
    inc[:g["ns"]] = 0.0
    return float(inc.max())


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
    tr = P.train_long(g, packed, subject, seed, U, log=log, checkpoints=())
    wpath = OUT / "weights" / f"{arm}_A{subject:02d}_s{seed}_U{U}.npz"
    D.save_weights(g, wpath)
    mass = free_mass_max(g)
    rec = {
        "stage": "M34F", "kind": kind, "arm": arm, "subject": int(subject), "seed": int(seed),
        "U": int(U), "alpha": float(g["alpha"]), "ns": int(g["ns"]), "standardize": standardize,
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
    from ep_eeg.m13_common import env_info, write_receipt
    rec["env"] = env_info()
    rec["wall_s"] = time.time() - t0
    rec["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    path = OUT / kind / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"
    write_receipt(path, rec)
    acc = None if "test" not in rec else rec["test"]["acc"]
    log(f"DONE acc={acc} mass={mass:.4g} gap={rec['symmetry_gap']:.3g} alpha={g['alpha']:.6g} -> {path}")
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
    report = {"baseline": SCREEN_BASE, "line": GATE, "promote": [], "arms": {}}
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


def paired(arm):
    tables = {"versus_dual": DUAL, "versus_m20c": M20C, "versus_m31e": M31_SEEDS, "versus_m28e": M28_SEEDS}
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
            **{name: _pack(got - _rows(table, seed)) for name, table in tables.items()},
            "versus_c": _pack(got - np.asarray(C_SEEDS[seed], float)),
        }
    if len(got_seeds) == 3:
        subj = np.mean(np.stack(got_seeds), axis=0)
        versus = {name: _pack(subj - _subject_means(table)) for name, table in tables.items()}
        versus["versus_c"] = _pack(subj - np.mean(np.stack([np.asarray(v, float) for v in C_SEEDS]), axis=0))
        dual = versus["versus_dual"]
        out["subject_means"] = subj.tolist()
        out["three_seed_mean"] = float(subj.mean())
        out["subject_mean_tests"] = versus
        out["crown"] = bool(dual["mean"] >= CROWN_DIFF and dual["p"] < 0.05)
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
