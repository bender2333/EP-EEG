"""M32F: one band-and-lake pool, or a causal trial baseline, on the four-band graph.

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
from . import m28e as Q
from .m24e import C_SEED

SIGMA = 1.0
LAM = 0.05
FREE_CAP = 0.90
U = 1500
ARM1 = "m32f_band_lake_divnorm_m28e_u1500"
ARM2 = "m32f_causal_tonic_adaptation_m28e_u1500"
ARMS = (ARM1, ARM2)
SCREEN_BASE = 0.701388888888889
GATE = SCREEN_BASE + 0.015
OUT = D.ROOT / "receipts" / "M32F"


def band_lake(feat, n_ch=D.NL):
    """Divide each (band, lake) block by sqrt(1 + its own mean square)."""
    x = np.asarray(feat, float)
    if x.shape[-1] % n_ch != 0:
        raise ValueError("the source axis is not a whole number of bands")
    n_bands = x.shape[-1] // n_ch
    owners = D.lake_of_channel()
    flat = x.reshape(-1, n_bands, n_ch).copy()
    for band in range(n_bands):
        for lake in np.unique(owners):
            idx = np.flatnonzero(owners == lake)
            block = flat[:, band, idx]
            pool = np.mean(block * block, axis=1, keepdims=True)
            flat[:, band, idx] = block / np.sqrt(SIGMA ** 2 + pool)
    return flat.reshape(x.shape)


def causal_adapt(raw_tr, raw_va, lam=LAM):
    """(x - mu_entering_the_trial) / sigma_train. Mu updates after the trial."""
    raw_tr = np.asarray(raw_tr, float)
    raw_va = np.asarray(raw_va, float)
    width = raw_tr.shape[-1]
    train_rows = raw_tr.reshape(-1, width)
    mu0 = train_rows.mean(axis=0)
    std = train_rows.std(axis=0)
    std = np.where(std < 1e-12, 1.0, std)

    def walk(raw, mu):
        out = np.empty_like(raw)
        for n in range(len(raw)):
            out[n] = (raw[n] - mu) / std
            trial_mean = raw[n].mean(axis=0)
            mu = (1.0 - lam) * mu + lam * trial_mean
        return out, mu

    train, mu = walk(raw_tr, mu0.copy())
    val, mu = walk(raw_va, mu)
    stats = {"mean": mu0, "std": std, "lambda": float(lam), "mu_end": mu}
    return train, val, stats


def _raw_pack(data):
    bands = Q.bands_of(Q.ARM_4)
    return (P.logpower_raw(data["train"]["seg"], bands),
            P.logpower_raw(data["val"]["seg"], bands),
            np.asarray(data["train"]["y"], int),
            np.asarray(data["val"]["y"], int),
            bands)


def prepare_and_pack(data, subject, seed, arm):
    g = Q.prepare(subject, seed, Q.ARM_4)
    if arm == ARM1:
        packed = Q.pack_for(data, Q.ARM_4)
        packed = dict(packed)
        packed["train"] = band_lake(packed["train"])
        packed["val"] = band_lake(packed["val"])
        packed["standardize"] = dict(packed["standardize"])
        packed["standardize"]["divisive"] = "band_lake"
        packed["standardize"]["sigma"] = SIGMA
    elif arm == ARM2:
        raw_tr, raw_va, ytr, yva, bands = _raw_pack(data)
        train, val, stats = causal_adapt(raw_tr, raw_va)
        packed = {
            "train": train, "val": val, "ytrain": ytr, "yval": yva,
            "standardize": {
                "mean": stats["mean"], "std": stats["std"], "eps": L.EPS,
                "bands": [list(b) for b in bands], "lambda": stats["lambda"],
                "adaptation": "causal_trial_mean",
            },
        }
    else:
        raise ValueError(arm)
    return g, packed


def free_mass_max(g):
    eff = np.asarray(g["lr"].brain.efficacy, float)
    inc = np.bincount(g["post"], np.abs(eff) * g["lip"][g["pre"]] * g["ff"], minlength=g["n"])
    inc = inc.astype(float)
    inc[: g["ns"]] = 0.0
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
    tr = P.train_long(g, packed, subject, seed, U, log=log, checkpoints=(500, 1000))
    wpath = OUT / "weights" / f"{arm}_A{subject:02d}_s{seed}_U{U}.npz"
    D.save_weights(g, wpath)
    mass = free_mass_max(g)
    rec = {
        "stage": "M32F", "kind": kind, "arm": arm, "subject": int(subject), "seed": int(seed),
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
    if np.allclose(d, 0):
        return {"mean": 0.0, "win": 0, "tie": 9, "loss": 0, "p": 1.0}
    win = int((d > 1e-12).sum())
    loss = int((d < -1e-12).sum())
    return {"mean": float(d.mean()), "win": win, "tie": 9 - win - loss, "loss": loss,
            "p": float(wilcoxon(d, alternative="two-sided").pvalue)}


def paired(arm):
    out = {"arm": arm, "seeds": {}}
    for seed in (0, 1, 2):
        got = _nine(arm, seed)
        if got is None:
            out["seeds"][str(seed)] = {"ready": False}
            continue
        got = np.asarray(got, float)
        cvec = np.asarray([D.C_U500[i] for i in range(1, 10)] if seed == 0 else C_SEED[seed], float)
        out["seeds"][str(seed)] = {
            "ready": True, "acc": got.tolist(), "mean": float(got.mean()),
            "versus_m28e": _pack(got - np.asarray(_m28(seed), float)),
            "versus_c": _pack(got - cvec),
        }
    ready = [out["seeds"][str(s)] for s in (0, 1, 2) if out["seeds"][str(s)].get("ready")]
    if len(ready) == 3:
        out["three_seed_mean"] = float(np.mean([row["mean"] for row in ready]))
    path = OUT / f"paired_{arm}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    return out


def _m28(seed):
    return {
        0: (0.6458333333333334, 0.4270833333333333, 0.7083333333333334, 0.5208333333333334,
            0.3854166666666667, 0.3854166666666667, 0.7708333333333334, 0.75, 0.71875),
        1: (0.6041666666666666, 0.4791666666666667, 0.6875, 0.3854166666666667,
            0.3854166666666667, 0.3958333333333333, 0.75, 0.7604166666666666, 0.7083333333333334),
        2: (0.6770833333333334, 0.3854166666666667, 0.7291666666666666, 0.4479166666666667,
            0.375, 0.3854166666666667, 0.7708333333333334, 0.7604166666666666, 0.7291666666666666),
    }[seed]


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
