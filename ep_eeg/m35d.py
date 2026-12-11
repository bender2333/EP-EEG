"""M35D: 4–44 Hz on the M36E outlet, and Ledoit-Wolf in place of γ=0.05.

T session only. Both arms keep the M36E WTA outlet. Arm 1 adds the
36–40 Hz and 40–44 Hz bands. Arm 2 leaves the eight bands alone and lets
each training covariance pick its own Ledoit-Wolf coefficient.
"""
from __future__ import annotations
import argparse, hashlib, time, warnings

import numpy as np

from . import m20d as D
from . import m21c as C21
from . import m21e as E
from . import m22e as F
from . import m36e as G
from .m20c import csp_logpower
from .m35e import fit_extremal

U = 1500
GAMMA = 0.05
BANDS8 = tuple((float(lo), float(lo + 4)) for lo in range(4, 36, 4))
BANDS10 = tuple((float(lo), float(lo + 4)) for lo in range(4, 44, 4))
ARM_BAND = "m35d_10band_4_44hz_laplacian_wta"
ARM_LW = "m35d_ledoit_wolf_adaptive_shrinkage_8band_wta"
ARMS = (ARM_BAND, ARM_LW)
N_SRC = {ARM_BAND: 80, ARM_LW: 64}
CROWN_LINE = 0.7000
M36_GRAND = 0.6967592592592593
OUT = D.ROOT / "receipts" / "M35D"


def ledoit_wolf_extremal(seg, y, bands):
    """Two alternate CSP rows per class per band. Shrinkage is Ledoit-Wolf.

    The coefficient is the one ``CSP(reg='ledoit_wolf')`` computes on the
    concatenated training epochs of that covariance. Validation epochs are
    not in the fit. Each one-vs-rest problem contributes the rest pool and
    the target class, in that order.
    """
    from mne.decoding import CSP
    from sklearn.covariance import LedoitWolf

    seg = np.asarray(seg, np.float64)
    y = np.asarray(y, int)
    if len(seg) != len(y):
        raise ValueError("CSP fit needs one label per training trial")
    filters = []
    gammas = []
    recorded = []
    real_fit = LedoitWolf.fit

    def _fit(self, X, y=None, *args, **kwargs):
        out = real_fit(self, X, y, *args, **kwargs)
        recorded.append(float(self.shrinkage_))
        return out

    LedoitWolf.fit = _fit
    try:
        for bi, (lo, hi) in enumerate(bands):
            x = D.bandpass(seg, lo, hi)
            rows = []
            for c in range(4):
                yb = (y == c).astype(np.int64)
                if len(np.unique(yb)) < 2:
                    raise RuntimeError(f"class {c} is missing from the training trials")
                recorded.clear()
                csp = CSP(
                    n_components=2, reg="ledoit_wolf", component_order="alternate",
                    transform_into="csp_space", log=None,
                )
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    csp.fit(x, yb)
                if len(recorded) != 2:
                    raise RuntimeError(f"expected two Ledoit-Wolf fits, got {len(recorded)}")
                gammas.append({
                    "band": [float(lo), float(hi)], "band_index": bi, "class": c,
                    "rest": recorded[0], "target": recorded[1],
                })
                w = np.asarray(csp.filters_, float)
                if w.shape[0] < 2:
                    raise RuntimeError("alternate CSP returned fewer than two rows")
                rows.append(w[0].copy())
                rows.append(w[1].copy())
            filters.append(np.stack(rows, 0))
    finally:
        LedoitWolf.fit = real_fit
    out = np.stack(filters, 0)
    if out.shape[1] != 8:
        raise RuntimeError(f"expected 8 filters per band, got {out.shape[1]}")
    coeffs = [g[k] for g in gammas for k in ("rest", "target")]
    summary = {
        "estimator": "sklearn.covariance.LedoitWolf",
        "assume_centered": True,
        "n": len(coeffs),
        "median": float(np.median(coeffs)),
        "target_median": float(np.median([g["target"] for g in gammas])),
        "min": float(np.min(coeffs)),
        "max": float(np.max(coeffs)),
        "per_covariance": gammas,
    }
    return out, summary


def pack(data, arm):
    ytr = np.asarray(data["train"]["y"], int)
    seg_tr = np.asarray(data["train"]["seg"], np.float64)
    seg_va = np.asarray(data["val"]["seg"], np.float64)
    lap_tr = G.laplacian(seg_tr)
    lap_va = G.laplacian(seg_va)
    gamma = None
    if arm == ARM_BAND:
        bands, reg = BANDS10, GAMMA
        filters = fit_extremal(lap_tr, ytr, bands, reg=reg)
    elif arm == ARM_LW:
        bands, reg = BANDS8, "ledoit_wolf"
        filters, gamma = ledoit_wolf_extremal(lap_tr, ytr, bands)
    else:
        raise ValueError(arm)
    raw_tr = csp_logpower(lap_tr, filters, bands)
    raw_va = csp_logpower(lap_va, filters, bands)
    if raw_tr.shape[-1] != N_SRC[arm]:
        raise RuntimeError(f"expected {N_SRC[arm]} sources, got {raw_tr.shape[-1]}")
    ztr, zva, meta = C21.causal_adapt(raw_tr, raw_va, G.LAM)
    meta = dict(meta)
    meta["bands"] = [list(b) for b in bands]
    meta["reg"] = reg
    meta["n_sources"] = int(N_SRC[arm])
    meta["laplacian"] = True
    meta["wta"] = True
    return {
        "train": ztr, "val": zva, "ytrain": ytr,
        "yval": np.asarray(data["val"]["y"], int),
        "filters": filters, "standardize": meta, "gamma": gamma,
    }


def prepare(subject, seed, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    g = C21.build_sources(21000 + 100 * int(subject) + int(seed), N_SRC[arm])
    g = G.apply_wta(g)
    g["leak"] = np.ones(g["n"], float)
    g["alpha"] = F.ALPHA_HALF
    g["arm_m22"] = arm
    g["arm_m35d"] = arm
    return g


def _jsonable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def run_job(subject, arm, seed, U=U, log=print):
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
    rho0 = G.free_row_mass(g)
    if not cert0.get("certified") or sym0 != 0.0:
        raise RuntimeError(f"init certificate or symmetry failed for {arm}")
    if rho0 > G.RHO_CAP + 1e-8:
        raise RuntimeError(f"initial free row mass {rho0} exceeds 0.80")
    tr = G._train_wta(g, packed, subject, seed, U, log)
    te, _ = F.evaluate(g, packed["val"], packed["yval"], packed["ytrain"])
    tr_sc, _ = F.evaluate(g, packed["train"], packed["ytrain"], packed["ytrain"])
    probes = G._outlet_lda(g, packed)
    pred = te.pop("pred")
    tr_sc.pop("pred", None)
    wpath = OUT / "weights" / f"{arm}_A{subject:02d}_s{seed}_U{U}.npz"
    wpath.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        wpath, eff=np.asarray(g["lr"].brain.efficacy, float),
        bias=np.asarray(g["lr"].brain.bias, float),
        csp_filters=np.asarray(packed["filters"], float),
    )
    from ep_eeg.m13_common import env_info, write_receipt
    gamma = packed["gamma"]
    rec = {
        "stage": "M35D", "split": "val", "subject": int(subject), "arm": arm, "seed": int(seed),
        "U": int(U), "alpha": float(g["alpha"]), "n_sources": int(g["ns"]),
        "standardize": _jsonable(packed["standardize"]),
        "gamma_median": None if gamma is None else gamma["median"],
        "gamma_target_median": None if gamma is None else gamma["target_median"],
        "gamma": _jsonable(gamma) if gamma is not None else None,
        "cert_init": cert0, "symmetry_init": sym0, "row_mass_init": rho0,
        "sense_condition": sense, "train": tr,
        "test": te, "train_score": tr_sc, "pred": pred, "y": packed["yval"].tolist(),
        "probes": probes, "symmetry_gap": E.symmetry_gap(g),
        "data_sha256": hashlib.sha256(
            np.ascontiguousarray(packed["train"]).tobytes()
            + np.ascontiguousarray(packed["val"]).tobytes()
        ).hexdigest(),
        "e_seal": seal, "env": env_info(), "weights": str(wpath.relative_to(D.ROOT)),
        "wall_s": time.time() - t0, "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "crashed": bool(tr["crashed"]), "certified_end": bool(tr["certified_end"]),
    }
    write_receipt(OUT / "confirm" / f"{arm}_A{subject:02d}_s{seed}_U{U}.json", rec)
    log(f"DONE acc={te['acc']:.4f} sym={rec['symmetry_gap']} gamma={rec['gamma_median']}")
    return rec


def _existing(arm, subject, seed):
    path = OUT / "confirm" / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"
    return path if path.is_file() else None


def _run_missing(arm):
    for seed in (0, 1, 2):
        for subject in range(1, 10):
            if _existing(arm, subject, seed):
                print("exists", arm, subject, seed, flush=True)
                continue
            run_job(subject, arm, seed, log=lambda m, arm=arm, s=subject, seed=seed: print(
                f"[{arm} A{s:02d} s{seed}] {m}", flush=True))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args(argv)
    if a.all:
        for arm in ARMS:
            _run_missing(arm)
        return
    if a.arm is None:
        ap.error("--arm or --all")
    _run_missing(a.arm)


if __name__ == "__main__":
    main()
