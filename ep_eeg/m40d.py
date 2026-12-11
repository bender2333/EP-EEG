"""M40D: common-average reference before the M38E Laplacian, or two CSP epochs.

T-val is runs 0-3 train and runs 4-5 validation. The E session is loaded
only by a transfer job, after a T-val mean has beaten M38E.
"""
from __future__ import annotations
import argparse, hashlib, os, time

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("MNE_DATA", "/workspace/mne_data")

import numpy as np
from dataclasses import replace

from . import m20c as C20
from . import m20d as D
from . import m21c as C21
from . import m21e as E
from . import m22e as F
from .m26e import EPS
from .m35e import GAMMA, fit_extremal, laplacian
from .m36e import (
    RHO_CAP, _jsonable, _outlet_lda, _train_wta, apply_wta, free_row_mass,
)
from .m37e import DECAY, phasic_of, split_sensory, _train_standardize, pack as pack_phasic
from eval.preprocess import SUB_STARTS, WIN_LEN

U = 1500
LINE = 0.7141203703703703
ARM_CAR = "m40d_car_then_laplacian_on_m38e"
ARM_EPOCH = "m40d_dual_epoch_csp_on_m38e"
ARMS = (ARM_CAR, ARM_EPOCH)
# Segment sample 0 is cue+0.5 s. Early is cue+[0.5, 2.0) s. Late is cue+[1.5, 3.5) s.
EARLY = slice(0, 375)
LATE = slice(250, 750)
N_EARLY = 5
OUT = D.ROOT / "receipts" / "M40D"


def _csp_rows(x, y):
    from mne.decoding import CSP
    y = np.asarray(y, int)
    rows = []
    for c in range(4):
        yb = (y == c).astype(np.int64)
        if len(np.unique(yb)) < 2:
            raise RuntimeError(f"class {c} is missing from the training trials")
        csp = CSP(n_components=2, reg=GAMMA, component_order="alternate", transform_into="csp_space", log=None)
        csp.fit(np.asarray(x, np.float64), yb)
        w = np.asarray(csp.filters_, float)
        if w.shape[0] < 2:
            raise RuntimeError("alternate CSP returned fewer than two rows")
        rows.append(w[0].copy())
        rows.append(w[1].copy())
    out = np.stack(rows, 0)
    if out.shape != (8, x.shape[1]):
        raise RuntimeError(f"expected (8, {x.shape[1]}) filters, got {out.shape}")
    return out


def fit_slice(seg_lap, y, sl):
    """CSP on one time slice of a segment that is band-passed over all 750 samples."""
    filters = []
    seg_lap = np.asarray(seg_lap, np.float64)
    for lo, hi in C20.BANDS8:
        filters.append(_csp_rows(D.bandpass(seg_lap, lo, hi)[:, :, sl], y))
    return np.stack(filters, 0)


def assigned_logpower(seg_lap, early, late):
    """64 log-powers. Subwindows 0-4 use early filters and 5-10 use late filters."""
    seg_lap = np.asarray(seg_lap, np.float64)
    if early.shape != late.shape or early.shape[0] != 8:
        raise RuntimeError("the two epochs need the same 8-band filter bank")
    n = len(seg_lap)
    out = np.zeros((n, len(SUB_STARTS), 64), np.float64)
    col = 0
    for b, (lo, hi) in enumerate(C20.BANDS8):
        bp = D.bandpass(seg_lap, lo, hi)
        for row in range(8):
            for t, start in enumerate(SUB_STARTS):
                w = early[b, row] if t < N_EARLY else late[b, row]
                proj = np.einsum("ncT,c->nT", bp[:, :, start:start + WIN_LEN], w)
                out[:, t, col] = np.log(EPS + np.mean(proj * proj, axis=-1))
            col += 1
    return out


def _phasic(raw_tr, raw_va):
    ztr, zva, meta = C21.causal_adapt(raw_tr, raw_va, 0.05)
    ptr, pva = phasic_of(ztr), phasic_of(zva)
    ptr, pva, mu, std = _train_standardize(ptr, pva)
    meta = dict(meta)
    meta.update(phasic_mean=mu, phasic_std=std, reg=float(GAMMA), n_sources=128, n_sub=11)
    train = np.concatenate([ztr, ptr], axis=-1)
    val = np.concatenate([zva, pva], axis=-1)
    return train, val, meta


def load_segments(subject, spatial=""):
    """Fit on T runs 0-3. Return train and validation segments. Does not load E."""
    from ep_eeg.data import _runs_T
    from eval import preprocess as P
    runs = _runs_T(int(subject))
    pp = P.fit_preproc(runs[:4], spatial=spatial)
    seg_tr, ytr = P.epochs(runs[:4], pp)
    seg_va, yva = P.epochs(runs[4:6], pp)
    return {"train": {"seg": seg_tr, "y": ytr}, "val": {"seg": seg_va, "y": yva}, "spatial": pp.spatial}


def pack(data, arm):
    ytr = np.asarray(data["train"]["y"], int)
    if arm == ARM_CAR:
        packed = pack_phasic(data, "m37e_m36e_wta_phasic_tonic_decay")
        meta = dict(packed["standardize"])
        meta.update(kind=arm, spatial="car")
        packed = dict(packed)
        packed["standardize"] = meta
    elif arm == ARM_EPOCH:
        seg_tr = laplacian(np.asarray(data["train"]["seg"], np.float64))
        seg_va = laplacian(np.asarray(data["val"]["seg"], np.float64))
        early = fit_slice(seg_tr, ytr, EARLY)
        late = fit_slice(seg_tr, ytr, LATE)
        raw_tr = assigned_logpower(seg_tr, early, late)
        raw_va = assigned_logpower(seg_va, early, late)
        train, val, meta = _phasic(raw_tr, raw_va)
        meta.update(kind=arm, spatial="", early_samples=[EARLY.start, EARLY.stop],
                    late_samples=[LATE.start, LATE.stop], n_early_sub=N_EARLY)
        packed = {
            "train": np.ascontiguousarray(train), "val": np.ascontiguousarray(val),
            "ytrain": ytr, "yval": np.asarray(data["val"]["y"], int),
            "filters": np.stack([early, late], 0), "standardize": meta,
        }
    else:
        raise ValueError(arm)
    if packed["train"].shape[-1] != 128 or packed["train"].shape[1] != 11:
        raise RuntimeError(f"pack shape {packed['train'].shape}")
    return packed


def prepare(subject, seed):
    init = 21000 + 100 * int(subject) + int(seed)
    g = apply_wta(split_sensory(C21.build_sources(init, 128)))
    g["leak"] = np.ones(g["n"], float)
    g["alpha"] = F.ALPHA_HALF
    g["lr"].config = replace(g["lr"].config, decay=DECAY)
    return g


def run_job(subject, arm, seed, kind="confirm", data=None, log=print):
    t0 = time.time()
    seal = None if kind == "transfer" else D.seal_or_stop()
    if data is None:
        data = load_segments(subject, spatial="car" if arm == ARM_CAR else "")
    packed = pack(data, arm)
    g = prepare(subject, seed)
    xtr, _ = D._flat(packed, "train")
    if xtr.shape[1] != g["ns"]:
        raise RuntimeError(f"drive {xtr.shape[1]} != sources {g['ns']}")
    sense = D.condition_sensory(g, xtr)
    cert0 = E.certificate_now(g)
    rho0 = free_row_mass(g)
    sym0 = E.symmetry_gap(g)
    if not cert0.get("certified") or sym0 != 0.0 or rho0 > RHO_CAP + 1e-8:
        raise RuntimeError(f"init checks failed rho={rho0} sym={sym0}")
    trained = _train_wta(g, packed, subject, seed, U, log)
    wpath = OUT / "weights" / f"{arm}_A{int(subject):02d}_s{int(seed)}_U{U}.npz"
    wpath.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        wpath, eff=np.asarray(g["lr"].brain.efficacy, float),
        bias=np.asarray(g["lr"].brain.bias, float),
        csp_filters=np.asarray(packed["filters"], float),
    )
    from ep_eeg.m13_common import env_info, write_receipt
    rec = {
        "stage": "M40D", "protocol": "Tval" if kind == "confirm" else "T_to_E",
        "subject": int(subject), "arm": arm, "seed": int(seed), "U": U,
        "n_sources": int(g["ns"]), "decay": float(g["lr"].config.decay),
        "standardize": _jsonable(packed["standardize"]),
        "cert_init": cert0, "row_mass_init": rho0, "symmetry_init": sym0,
        "sense_condition": sense, "train": trained,
        "symmetry_gap": E.symmetry_gap(g), "crashed": bool(trained["crashed"]),
        "certified_end": bool(trained["certified_end"]), "e_seal": seal,
        "weights": str(wpath.relative_to(D.ROOT)), "env": env_info(),
        "wall_s": time.time() - t0, "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if not trained["crashed"]:
        te, _ = F.evaluate(g, packed["val"], packed["yval"], packed["ytrain"])
        tr_sc, _ = F.evaluate(g, packed["train"], packed["ytrain"], packed["ytrain"])
        pred = te.pop("pred")
        tr_sc.pop("pred", None)
        rec.update({
            "test": te, "train_score": tr_sc, "probes": _outlet_lda(g, packed),
            "pred": pred, "y": np.asarray(packed["yval"]).tolist(),
            "data_sha256": hashlib.sha256(
                np.ascontiguousarray(packed["train"]).tobytes() + np.ascontiguousarray(packed["val"]).tobytes()
            ).hexdigest(),
        })
        log(f"DONE {rec['protocol']} acc={te['acc']:.4f}")
    folder = "confirm" if kind == "confirm" else "transfer"
    write_receipt(OUT / folder / f"{arm}_A{int(subject):02d}_s{int(seed)}_U{U}.json", rec)
    return rec


def _existing(kind, arm, subject, seed):
    path = OUT / kind / f"{arm}_A{int(subject):02d}_s{int(seed)}_U{U}.json"
    return path if path.is_file() else None


def _transfer_data(subject, arm):
    from eval.holdout import load_e_session
    from eval import preprocess as P
    from ep_eeg.data import _runs_T
    os.environ["EPEEG_GATE"] = "1"
    runs_t = _runs_T(subject)
    runs_e = [P.run_arrays(r) for r in load_e_session(subject, gate_token="STAGE_GATE")]
    spatial = "car" if arm == ARM_CAR else ""
    pp = P.fit_preproc(runs_t, spatial=spatial)
    seg_t, y_t = P.epochs(runs_t, pp)
    seg_e, y_e = P.epochs(runs_e, pp)
    return {"train": {"seg": seg_t, "y": y_t}, "val": {"seg": seg_e, "y": y_e}, "spatial": pp.spatial}


def _run_missing(arm, kind="confirm"):
    for seed in (0, 1, 2):
        for subject in range(1, 10):
            if _existing(kind, arm, subject, seed):
                print("exists", arm, subject, seed, flush=True)
                continue
            data = _transfer_data(subject, arm) if kind == "transfer" else None
            run_job(subject, arm, seed, kind=kind, data=data, log=lambda m, arm=arm, s=subject, seed=seed: print(
                f"[{arm} A{s:02d} s{seed}] {m}", flush=True))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--transfer", choices=ARMS)
    a = ap.parse_args(argv)
    if a.transfer:
        _run_missing(a.transfer, kind="transfer")
        return
    if a.all:
        for arm in ARMS:
            _run_missing(arm)
        return
    if a.arm is None:
        ap.error("--arm, --all, or --transfer")
    _run_missing(a.arm)


if __name__ == "__main__":
    main()
