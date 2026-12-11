"""M32E: the dual reference at U=500, and a causal baseline on the Laplacian.

The neighbor table is imported from M31E and is not rebuilt.
"""
from __future__ import annotations
import argparse, json, os, time

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("MNE_DATA", "/workspace/mne_data")

import numpy as np

from . import m20d as D
from .m20d import C_U500
from . import m21e as E
from . import m22e as F
from . import m26e as L
from . import m27e as P
from .m31e import (
    ARM_DUAL as M31_DUAL, ARM_LAP as M31_LAP, C_MEAN, M28_MEAN, M29_MEAN, NEIGHBORS,
    logpower_laplacian, pack_for as pack31, prepare as prepare31,
)
from .m29e import BANDS7

LAM = 0.05
U_DUAL = 500
U_EMA = 1500
LINE_EMA = 0.7600
CROWN_DIFF = 0.025
REPRO_DUAL = {1: 0.8125, 3: 0.7395833333333334, 8: 0.7916666666666666}
M31_MEAN = [0.7673611111111112, 0.45486111111111116, 0.7777777777777778, 0.4895833333333333,
            0.4305555555555555, 0.4166666666666667, 0.7361111111111112, 0.78125, 0.6597222222222222]
M28_SEEDS = [
    [0.6458333333333334, 0.4270833333333333, 0.7083333333333334, 0.5208333333333334, 0.3854166666666667, 0.3854166666666667, 0.7708333333333334, 0.75, 0.71875],
    [0.6041666666666666, 0.4791666666666667, 0.6875, 0.3854166666666667, 0.3854166666666667, 0.3958333333333333, 0.75, 0.7604166666666666, 0.7083333333333334],
    [0.6770833333333334, 0.3854166666666667, 0.7291666666666666, 0.4479166666666667, 0.375, 0.3854166666666667, 0.7708333333333334, 0.7604166666666666, 0.7291666666666666],
]
M29_SEEDS = [
    [0.71875, 0.4375, 0.6770833333333334, 0.4479166666666667, 0.4895833333333333, 0.4479166666666667, 0.7604166666666666, 0.7916666666666666, 0.71875],
    [0.71875, 0.5, 0.6979166666666666, 0.4479166666666667, 0.4791666666666667, 0.4479166666666667, 0.75, 0.78125, 0.7604166666666666],
    [0.6875, 0.4791666666666667, 0.6666666666666666, 0.4375, 0.46875, 0.4479166666666667, 0.75, 0.78125, 0.6979166666666666],
]
M31_SEEDS = [
    [0.75, 0.4791666666666667, 0.75, 0.46875, 0.4375, 0.40625, 0.71875, 0.7708333333333334, 0.65625],
    [0.7708333333333334, 0.4479166666666667, 0.8333333333333334, 0.46875, 0.4895833333333333, 0.40625, 0.71875, 0.7708333333333334, 0.6979166666666666],
    [0.78125, 0.4375, 0.75, 0.53125, 0.3645833333333333, 0.4375, 0.7708333333333334, 0.8020833333333334, 0.625],
]
C_SEEDS = [
    [C_U500[s] for s in range(1, 10)],
    [0.25, 0.25, 0.2916666666666667, 0.25, 0.25, 0.2916666666666667, 0.25, 0.3645833333333333, 0.4270833333333333],
    [0.4479166666666667, 0.25, 0.3854166666666667, 0.25, 0.25, 0.2916666666666667, 0.34375, 0.5104166666666666, 0.4166666666666667],
]
ARM_DUAL = "m32e_dual_car_laplacian_7band_u500"
ARM_EMA = "m32e_laplacian_7band_causal_ema_u1500"
ARMS = (ARM_DUAL, ARM_EMA)
OUT = D.ROOT / "receipts" / "M32E"


def causal_adapt(raw_tr, raw_va, lam=LAM):
    """(x - mu entering the trial) / sigma_train. Mu updates after the trial."""
    raw_tr = np.asarray(raw_tr, float)
    raw_va = np.asarray(raw_va, float)
    width = raw_tr.shape[-1]
    rows = raw_tr.reshape(-1, width)
    mu0 = rows.mean(axis=0)
    std = rows.std(axis=0)
    std = np.where(std < 1e-12, 1.0, std)

    def walk(raw, mu):
        out = np.empty_like(raw)
        for n in range(len(raw)):
            out[n] = (raw[n] - mu) / std
            mu = (1.0 - lam) * mu + lam * raw[n].mean(axis=0)
        return out, mu

    train, mu = walk(raw_tr, mu0.copy())
    val, mu = walk(raw_va, mu)
    return train, val, {"mean": mu0, "std": std, "lambda": float(lam), "mu_end": mu}


def _u_of(arm):
    return U_DUAL if arm == ARM_DUAL else U_EMA


def prepare(subject, seed, arm):
    if arm == ARM_DUAL:
        return prepare31(subject, seed, M31_DUAL)
    if arm == ARM_EMA:
        return prepare31(subject, seed, M31_LAP)
    raise ValueError(arm)


def pack_for(data, arm):
    if arm == ARM_DUAL:
        return pack31(data, M31_DUAL)
    if arm != ARM_EMA:
        raise ValueError(arm)
    raw_tr = logpower_laplacian(data["train"]["seg"], BANDS7)
    raw_va = logpower_laplacian(data["val"]["seg"], BANDS7)
    train, val, stats = causal_adapt(raw_tr, raw_va)
    return {
        "train": train, "val": val,
        "ytrain": np.asarray(data["train"]["y"], int),
        "yval": np.asarray(data["val"]["y"], int),
        "standardize": {
            "mean": stats["mean"], "std": stats["std"], "eps": L.EPS,
            "bands": [list(b) for b in BANDS7], "lambda": stats["lambda"],
            "adaptation": "causal_trial_mean",
        },
    }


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
    if (rec["arm"] == ARM_DUAL and int(rec.get("seed", 0)) == 0
            and int(rec["subject"]) in REPRO_DUAL and not rec.get("repro_ok", False)):
        return False
    return True


def run_job(subject, arm, seed, U=None, kind="confirm"):
    import hashlib
    U = _u_of(arm) if U is None else int(U)
    t0 = time.time()
    seal = D.seal_or_stop()
    data = D.load_t(subject)
    packed = pack_for(data, arm)
    standardize = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in packed["standardize"].items()}
    g = prepare(subject, seed, arm)
    xtr, _ = D._flat(packed, "train")
    sense = D.condition_sensory(g, xtr)
    cert0 = E.certificate_now(g)
    if not cert0.get("certified"):
        raise RuntimeError(f"init certificate failed for {arm}")
    log = lambda m, a=arm, s=subject, seed=seed: print(f"[{a} A{s:02d} s{seed}] {m}", flush=True)
    marks = (500, 1000) if arm == ARM_EMA else ()
    tr = P.train_long(g, packed, subject, seed, U, log=log, checkpoints=marks)
    wpath = OUT / "weights" / f"{arm}_A{subject:02d}_s{seed}_U{U}.npz"
    D.save_weights(g, wpath)
    repro_ok = True
    if arm == ARM_DUAL and int(seed) == 0 and int(subject) in REPRO_DUAL:
        # Filled after the final score; the U=500 endpoint is the checkpoint.
        repro_ok = None
    rec = {
        "stage": "M32E", "kind": kind, "arm": arm, "subject": int(subject), "seed": int(seed),
        "U": int(U), "alpha": float(g["alpha"]), "ns": int(g["ns"]),
        "standardize": standardize, "cert_init": cert0, "sense_condition": sense, "train": tr,
        "crashed": bool(tr["crashed"]), "certified_end": bool(tr["certified_end"]),
        "symmetry_gap": E.symmetry_gap(g), "weights": str(wpath.relative_to(D.ROOT)), "e_seal": seal,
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
        if arm == ARM_EMA:
            rec["train"]["checkpoints"] = list(tr["checkpoints"]) + [{
                "u": int(U), "acc": te["acc"], "kappa": te["kappa"], "settle_rate": te["settle_rate"],
                **({"confusion": te["confusion"]} if int(subject) == 1 else {}),
            }]
        if arm == ARM_DUAL and int(seed) == 0 and int(subject) in REPRO_DUAL:
            repro_ok = abs(te["acc"] - REPRO_DUAL[int(subject)]) <= 1e-9
    rec["repro_ok"] = bool(repro_ok) if repro_ok is not None else True
    from ep_eeg.m13_common import env_info, write_receipt
    rec["env"] = env_info()
    rec["wall_s"] = time.time() - t0
    rec["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    path = OUT / kind / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"
    write_receipt(path, rec)
    acc = None if "test" not in rec else rec["test"]["acc"]
    log(f"DONE acc={acc} repro={rec['repro_ok']} -> {path}")
    _ledger(rec)
    return rec


def _ledger(rec):
    path = D.ROOT / "results.tsv"
    test = rec.get("test") or {}
    status = "crash" if rec.get("crashed") else "screen"
    row = (f"{rec.get('env', {}).get('commit', 'unknown')}\tM32E\t{rec['arm']}\t"
           f"{test.get('kappa', float('nan')):.6f}\t{test.get('acc', float('nan')):.6f}\t"
           f"{test.get('settle_rate', float('nan')):.4f}\t{rec['seed']}\t{rec.get('wall_s', float('nan')):.1f}\t"
           f"{status}\tA{rec['subject']:02d} U={rec['U']} {rec['kind']}\n")
    with path.open("a") as f:
        f.write(row)


def _load(arm, subject, seed, kind):
    p = OUT / kind / f"{arm}_A{subject:02d}_s{seed}_U{_u_of(arm)}.json"
    if not p.is_file():
        return None
    return json.loads(p.read_text())


def _kind_of(arm, subject, seed):
    if arm == ARM_DUAL:
        return "confirm"
    if seed == 0 and int(subject) in D.SCREEN and _load(arm, subject, 0, "screen"):
        return "screen"
    return "confirm"


def screen_decision():
    """Arm 2 only. Arm 1 is a direct nine-subject run."""
    arm = ARM_EMA
    accs, certs, sym, details = [], [], [], []
    ready = True
    for subject in D.SCREEN:
        rec = _load(arm, subject, 0, "screen")
        if rec is None or not valid_score(rec) or "test" not in rec:
            ready = False
            details.append({"subject": subject, "missing": rec is None})
            break
        accs.append(rec["test"]["acc"])
        certs.append(bool(rec["cert_init"].get("certified")) and bool(rec["certified_end"]))
        sym.append(rec["symmetry_gap"])
        details.append({"subject": subject, "acc": rec["test"]["acc"]})
    if not ready:
        return {"line": LINE_EMA, "promote": False, "details": details}
    mean = float(np.mean(accs))
    return {"line": LINE_EMA, "mean": mean, "acc": accs,
            "promote": bool(mean >= LINE_EMA and all(certs) and all(s == 0.0 for s in sym)),
            "details": details}


def _nine(arm, seed):
    accs = []
    for subject in range(1, 10):
        rec = _load(arm, subject, seed, _kind_of(arm, subject, seed))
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


def paired(arm):
    out = {"arm": arm, "seeds": {}, "crown": False}
    for seed in (0, 1, 2):
        got = _nine(arm, seed)
        if got is None:
            out["seeds"][str(seed)] = None
            continue
        diff = np.asarray(got, float)
        out["seeds"][str(seed)] = {
            "acc": got, "mean": float(diff.mean()),
            "versus": {
                "m28": _pack(diff - np.asarray(M28_SEEDS[seed])),
                "m29": _pack(diff - np.asarray(M29_SEEDS[seed])),
                "m31": _pack(diff - np.asarray(M31_SEEDS[seed])),
                "c": _pack(diff - np.asarray(C_SEEDS[seed])),
            },
        }
    means = _subject_means(arm)
    if means is None:
        out["three_seed"] = {"ready": False}
        return out

    versus = {
        "m28": _pack(means - np.asarray(M28_MEAN)),
        "m29": _pack(means - np.asarray(M29_MEAN)),
        "m31": _pack(means - np.asarray(M31_MEAN)),
        "c": _pack(means - np.asarray(C_MEAN)),
    }
    out["three_seed"] = {"ready": True, "per_subject": means.tolist(), "mean": float(means.mean()), "versus": versus}
    m28 = versus["m28"]
    out["crown"] = bool(m28["mean"] >= CROWN_DIFF and m28["p"] < 0.05)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("screen")
    s.add_argument("--arm", required=True, choices=ARMS)
    s.add_argument("--subject", type=int, required=True)
    s.add_argument("--seed", type=int, default=0)
    c = sub.add_parser("confirm")
    c.add_argument("--arm", required=True, choices=ARMS)
    c.add_argument("--seed", type=int, required=True)
    c.add_argument("--subject", type=int, required=True)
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
    kind = "screen" if a.cmd == "screen" else "confirm"
    seed = 0 if a.cmd == "screen" else a.seed
    if arm_is_direct_confirm(a):
        kind = "confirm"
        seed = a.seed
    if _load(a.arm, a.subject, seed, kind):
        print("exists", a.arm, a.subject, seed, flush=True)
        return
    run_job(a.subject, a.arm, seed, kind=kind)


def arm_is_direct_confirm(a):
    return a.cmd == "confirm" or (a.cmd == "screen" and a.arm == ARM_DUAL)


if __name__ == "__main__":
    main()
