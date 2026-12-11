"""M37E: decay plus split lakes, or a phasic copy, on the M36E outlet.

This file does not load an E session.
"""
from __future__ import annotations
import argparse, json, os, time
from dataclasses import replace

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("MNE_DATA", "/workspace/mne_data")

import numpy as np

from . import m20d as D
from . import m21c as C21
from . import m21e as E
from . import m22e as F
from .m36e import (
    ARM_WTA, M21_MEAN, M21_SEEDS, M32_MEAN, M32_SEEDS, RHO_CAP,
    _jsonable, _outlet_lda, _relearner, _train_wta, apply_wta, free_row_mass, pack as pack_wta,
    sign_flip,
)

U = 1500
DECAY = 1e-4
LINE = 0.7000
CROWN_P = 0.05
ARM_SPLIT = "m37e_m36e_wta_decay_split_lakes"
ARM_PH = "m37e_m36e_wta_phasic_tonic_decay"
ARMS = (ARM_SPLIT, ARM_PH)
N_SRC = {ARM_SPLIT: 64, ARM_PH: 128}
OUT = D.ROOT / "receipts" / "M37E"
M36_SEEDS = [
    [0.7291666666666666, 0.5208333333333334, 0.8645833333333334, 0.5625, 0.71875, 0.4270833333333333, 0.8645833333333334, 0.7916666666666666, 0.75],
    [0.7291666666666666, 0.53125, 0.8541666666666666, 0.5729166666666666, 0.7291666666666666, 0.46875, 0.8541666666666666, 0.7708333333333334, 0.7604166666666666],
    [0.7395833333333334, 0.53125, 0.84375, 0.6041666666666666, 0.71875, 0.4166666666666667, 0.8854166666666666, 0.8125, 0.7604166666666666],
]
M36_MEAN = [0.7326388888888888, 0.5277777777777778, 0.8541666666666666, 0.579861111111111, 0.7222222222222222,
            0.4375, 0.8680555555555555, 0.7916666666666666, 0.7569444444444443]
M24_SEEDS = [
    [0.75, 0.53125, 0.8020833333333334, 0.5520833333333334, 0.7291666666666666, 0.4479166666666667, 0.875, 0.75, 0.75],
    [0.7708333333333334, 0.53125, 0.84375, 0.5625, 0.6666666666666666, 0.4479166666666667, 0.8854166666666666, 0.7604166666666666, 0.7604166666666666],
    [0.7604166666666666, 0.5416666666666666, 0.8333333333333334, 0.5729166666666666, 0.6354166666666666, 0.4375, 0.8854166666666666, 0.7604166666666666, 0.75],
]
M24_MEAN = [0.7604166666666666, 0.5347222222222222, 0.826388888888889, 0.5625, 0.6770833333333334,
            0.4444444444444445, 0.8819444444444443, 0.7569444444444443, 0.7534722222222222]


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


def halves(g):
    small = np.asarray(g["small"], int)
    return set(small[:, :2].ravel().tolist()), set(small[:, 2:].ravel().tolist())


def split_sensory(g):
    """Drop sensory edges that cross the two small-lake halves. Keep the weights."""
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
    packed = pack_wta(data, ARM_WTA)
    if arm == ARM_SPLIT:
        return packed
    if arm != ARM_PH:
        raise ValueError(arm)
    ptr, pva = phasic_of(packed["train"]), phasic_of(packed["val"])
    ptr, pva, mu, std = _train_standardize(ptr, pva)
    meta = dict(packed["standardize"])
    meta["phasic_mean"] = mu
    meta["phasic_std"] = std
    meta["kind"] = "causal_ema_plus_phasic"
    meta["n_sources"] = N_SRC[ARM_PH]
    return {
        "train": np.ascontiguousarray(np.concatenate([packed["train"], ptr], axis=-1)),
        "val": np.ascontiguousarray(np.concatenate([packed["val"], pva], axis=-1)),
        "ytrain": packed["ytrain"], "yval": packed["yval"],
        "filters": packed["filters"], "standardize": meta,
    }


def prepare(subject, seed, arm):
    init = 21000 + 100 * int(subject) + int(seed)
    if arm == ARM_SPLIT:
        g = apply_wta(split_sensory(C21.build_sources(init, 64)))
    elif arm == ARM_PH:
        g = apply_wta(C21.build_sources(init, 128))
    else:
        raise ValueError(arm)
    g["leak"] = np.ones(g["n"], float)
    g["alpha"] = F.ALPHA_HALF
    g["lr"].config = replace(g["lr"].config, decay=DECAY)
    g["arm_m22"] = arm
    g["arm_m37"] = arm
    return g


def valid_score(rec):
    if rec.get("crashed") or not rec.get("certified_end"):
        return False
    if not rec.get("cert_init", {}).get("certified", False):
        return False
    if rec.get("symmetry_gap") != 0.0:
        return False
    if float(rec.get("row_mass_init", 9.0)) > RHO_CAP + 1e-8:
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
    if xtr.shape[1] != g["ns"] or g["ns"] != N_SRC[arm]:
        raise RuntimeError(f"drive width {xtr.shape[1]} != sources {g['ns']}")
    if float(g["lr"].config.decay) != DECAY:
        raise RuntimeError("decay was not set")
    sense = D.condition_sensory(g, xtr)
    cert0 = E.certificate_now(g)
    sym0 = E.symmetry_gap(g)
    rho0 = free_row_mass(g)
    if not cert0.get("certified") or sym0 != 0.0 or rho0 > RHO_CAP + 1e-8:
        raise RuntimeError(f"init checks failed rho={rho0} sym={sym0}")
    log = lambda m, a=arm, s=subject, seed=seed: print(f"[{a} A{s:02d} s{seed}] {m}", flush=True)
    tr = _train_wta(g, packed, subject, seed, U, log)
    wpath = OUT / "weights" / f"{arm}_A{subject:02d}_s{seed}_U{U}.npz"
    wpath.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        wpath, eff=np.asarray(g["lr"].brain.efficacy, float),
        bias=np.asarray(g["lr"].brain.bias, float),
        csp_filters=np.asarray(packed["filters"], float),
    )
    rec = {
        "stage": "M37E", "kind": kind, "arm": arm, "subject": int(subject), "seed": int(seed),
        "U": int(U), "alpha": float(g["alpha"]), "n_sources": int(g["ns"]),
        "decay": float(g["lr"].config.decay),
        "standardize": _jsonable(packed["standardize"]),
        "cert_init": cert0, "symmetry_init": sym0, "row_mass_init": rho0,
        "sense_condition": sense, "train": tr, "crashed": bool(tr["crashed"]),
        "certified_end": bool(tr["certified_end"]), "symmetry_gap": E.symmetry_gap(g),
        "weights": str(wpath.relative_to(D.ROOT)), "e_seal": seal,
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
            "probes": probes,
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
    row = (f"{rec.get('env', {}).get('commit', 'unknown')}\tM37E\t{rec['arm']}\t"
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


def _tables(seed=None):
    if seed is None:
        return {"m36": M36_MEAN, "m24": M24_MEAN, "m21": M21_MEAN, "m32": M32_MEAN}
    return {"m36": M36_SEEDS[seed], "m24": M24_SEEDS[seed], "m21": M21_SEEDS[seed], "m32": M32_SEEDS[seed]}


def paired(arm):
    out = {"arm": arm, "seeds": {}, "crown": False}
    for seed in (0, 1, 2):
        got = _nine(arm, seed)
        if got is None:
            out["seeds"][str(seed)] = None
            continue
        diff = np.asarray(got, float)
        versus = {name: sign_flip(diff - np.asarray(vec)) for name, vec in _tables(seed).items()}
        out["seeds"][str(seed)] = {"acc": got, "mean": float(diff.mean()), "versus": versus}
    means = _subject_means(arm)
    if means is None:
        out["three_seed"] = {"ready": False}
        return out
    versus = {name: sign_flip(means - np.asarray(vec)) for name, vec in _tables().items()}
    grand = float(means.mean())
    out["three_seed"] = {"ready": True, "per_subject": means.tolist(), "mean": grand, "versus": versus}
    out["crown"] = bool(grand > LINE and versus["m32"]["p"] < CROWN_P)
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
    run_job(a.subject, a.arm, a.seed)


if __name__ == "__main__":
    main()
