"""M38D: Riemannian tangent coordinates, or three ERD phases, on the split lakes.

T-val is runs 0-3 train and runs 4-5 validation. The E session is loaded
only by run_transfer, and only after a T-val mean has beaten M38E.
"""
from __future__ import annotations
import argparse, hashlib, os, time

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("MNE_DATA", "/workspace/mne_data")

import numpy as np

from . import m20d as D
from . import m21c as C21
from . import m21e as E
from . import m22e as F
from .m20c import BANDS8
from .m26e import EPS
from .m35e import GAMMA, fit_extremal, laplacian
from .m36e import RHO_CAP, _outlet_lda, _train_wta, free_row_mass
from .m37e import _train_standardize
from .m38e import ARM_SPLIT, prepare as prepare_split

U = 1500
RIDGE = 1e-5
ARM_RIEMANN = "m38d_riemann_tangent_on_m38e"
ARM_PHASE = "m38d_three_phase_erd_on_m38e"
ARMS = (ARM_RIEMANN, ARM_PHASE)
LINE = 0.7141203703703703
# Cue-relative windows, half-up sample edges on the cue+0.5 segment.
PHASE_SLICES = ((0, 313), (188, 563), (438, 750))
# Subwindow centers fall in A, A, then B through 2.0 s, then C. Overlaps take the later phase.
PHASE_OF_SUB = (0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2)
OUT = D.ROOT / "receipts" / "M38D"
M38_SEEDS = [
    [0.7604166666666666, 0.5208333333333334, 0.875, 0.5625, 0.7083333333333334, 0.5, 0.8854166666666666, 0.78125, 0.8229166666666666],
    [0.7604166666666666, 0.5104166666666666, 0.8645833333333334, 0.6145833333333334, 0.6979166666666666, 0.4895833333333333, 0.875, 0.7916666666666666, 0.8229166666666666],
    [0.7916666666666666, 0.5416666666666666, 0.84375, 0.5833333333333334, 0.6979166666666666, 0.46875, 0.8854166666666666, 0.8229166666666666, 0.8020833333333334],
]
M38_MEAN = [0.7708333333333334, 0.5243055555555555, 0.8611111111111112, 0.5868055555555557, 0.7013888888888888,
            0.4861111111111111, 0.8819444444444443, 0.798611111111111, 0.8159722222222222]
M37_SEEDS = [
    [0.7395833333333334, 0.5104166666666666, 0.8541666666666666, 0.59375, 0.6979166666666666, 0.5208333333333334, 0.8645833333333334, 0.78125, 0.8333333333333334],
    [0.7604166666666666, 0.5104166666666666, 0.8645833333333334, 0.5833333333333334, 0.6979166666666666, 0.5, 0.8541666666666666, 0.7916666666666666, 0.84375],
    [0.7604166666666666, 0.53125, 0.84375, 0.5729166666666666, 0.6875, 0.4895833333333333, 0.8958333333333334, 0.7916666666666666, 0.8020833333333334],
]
M37_MEAN = [0.7534722222222222, 0.517361111111111, 0.8541666666666666, 0.5833333333333334, 0.6944444444444443,
            0.5034722222222222, 0.8715277777777778, 0.7881944444444443, 0.826388888888889]


def _apply_sym(mats, func, clip=False):
    """Apply a scalar function to eigenvalues of symmetric matrices. mats is (..., n, n)."""
    mats = 0.5 * (mats + np.swapaxes(mats, -1, -2))
    evals, evecs = np.linalg.eigh(mats)
    if clip:
        evals = np.maximum(evals, 1e-12)
    return np.einsum("...ij,...j,...kj->...ik", evecs, func(evals), evecs)


def matrix_log(mats):
    return _apply_sym(mats, np.log, clip=True)


def matrix_exp(mats):
    return _apply_sym(mats, np.exp, clip=False)


def fisher_scores(x, y):
    """Between/within sum of squares. x is (trials, features)."""
    x = np.asarray(x, float)
    y = np.asarray(y, int)
    mu = x.mean(axis=0)
    between = np.zeros(x.shape[1])
    within = np.zeros(x.shape[1])
    for c in range(4):
        xc = x[y == c]
        if len(xc) == 0:
            raise RuntimeError(f"class {c} missing from the Fisher sample")
        between += len(xc) * (xc.mean(axis=0) - mu) ** 2
        within += ((xc - xc.mean(axis=0)) ** 2).sum(axis=0)
    return between / (within + 1e-12)


def top_fisher(x, y, k=8):
    scores = fisher_scores(x, y)
    order = np.lexsort((np.arange(len(scores)), -scores))
    return order[:k].astype(int), scores


def _trial_cov(x):
    """x is (trials, channels, time)."""
    x = x - x.mean(axis=-1, keepdims=True)
    return np.einsum("nct,ndt->ncd", x, x) / x.shape[-1]


def _projected_spd(cov, filters):
    """cov (trials, 22, 22), filters (8, 22) -> (trials, 8, 8) ridge-SPD."""
    s = np.einsum("fc,ncd,gd->nfg", filters, cov, filters)
    s = 0.5 * (s + np.swapaxes(s, -1, -2))
    s = s + RIDGE * np.eye(8)
    return s


def _tangent(spd, mean_log):
    """Affine-invariant log at the Log-Euclidean mean. spd is (trials, 8, 8)."""
    mean = matrix_exp(mean_log)
    half = _apply_sym(mean, lambda ev: 1.0 / np.sqrt(ev), clip=True)
    congr = np.einsum("ij,njk,kl->nil", half, spd, half)
    return matrix_log(congr)


def _offdiag(mats):
    idx = np.triu_indices(8, 1)
    return mats[:, idx[0], idx[1]]


def riemann_trials(seg, y, filters):
    """One 128-vector per training trial, plus the mean and the Fisher indices."""
    seg = laplacian(np.asarray(seg, np.float64))
    y = np.asarray(y, int)
    pieces, chosen, stats = [], [], []
    for b, (lo, hi) in enumerate(BANDS8):
        bp = D.bandpass(seg, lo, hi)
        spd = _projected_spd(_trial_cov(bp), filters[b])
        mean_log = matrix_log(spd).mean(axis=0)
        tangent = _tangent(spd, mean_log)
        diag = np.diagonal(tangent, axis1=1, axis2=2)
        off = _offdiag(tangent)
        keep, scores = top_fisher(off, y, 8)
        chosen.append({"band": b, "keep": keep.tolist(), "scores": scores.tolist()})
        stats.append(mean_log)
        pieces.append((diag, off[:, keep]))
    feat = np.concatenate([np.concatenate([d, o], axis=1) for d, o in pieces], axis=1)
    return feat, stats, chosen


def _riemann_pair(seg_tr, y_tr, seg_va, filters):
    tr, mean_logs, chosen = riemann_trials(seg_tr, y_tr, filters)
    seg = laplacian(np.asarray(seg_va, np.float64))
    cols = []
    for b, (lo, hi) in enumerate(BANDS8):
        bp = D.bandpass(seg, lo, hi)
        spd = _projected_spd(_trial_cov(bp), filters[b])
        tangent = _tangent(spd, mean_logs[b])
        diag = np.diagonal(tangent, axis1=1, axis2=2)
        off = _offdiag(tangent)[:, np.asarray(chosen[b]["keep"], int)]
        cols.append(np.concatenate([diag, off], axis=1))
    va = np.concatenate(cols, axis=1)
    if tr.shape[1] != 128 or va.shape[1] != 128:
        raise RuntimeError(f"Riemann width {tr.shape[1]}")
    return tr, va, {"mean_log": mean_logs, "chosen": chosen}


def _phase_logpower(seg, filters):
    seg = laplacian(np.asarray(seg, np.float64))
    n = len(seg)
    out = np.zeros((n, 3, 64), np.float64)
    cursor = 0
    for b, (lo, hi) in enumerate(BANDS8):
        bp = D.bandpass(seg, lo, hi)
        for row in range(8):
            w = filters[b, row]
            for phase, (a, c) in enumerate(PHASE_SLICES):
                proj = np.einsum("nct,c->nt", bp[:, :, a:c], w)
                out[:, phase, cursor] = np.log(EPS + np.mean(proj * proj, axis=-1))
            cursor += 1
    if cursor != 64:
        raise RuntimeError("phase bank is not 64 filters")
    return out


def _phase_sequence(logp):
    """logp is (trials, 3, 64). Return tonic and velocity, each (trials, 11, 64)."""
    tonic = np.zeros((len(logp), 11, 64), np.float64)
    vel = np.zeros_like(tonic)
    for t, phase in enumerate(PHASE_OF_SUB):
        tonic[:, t] = logp[:, phase]
        if phase > 0:
            vel[:, t] = logp[:, phase] - logp[:, phase - 1]
    return tonic, vel


def _tile(trial_feat):
    return np.repeat(trial_feat[:, None, :], 11, axis=1)


def _filters(seg, y):
    return fit_extremal(laplacian(np.asarray(seg, np.float64)), np.asarray(y, int), BANDS8, reg=GAMMA)


def pack(data, arm):
    seg_tr = np.asarray(data["train"]["seg"], np.float64)
    seg_va = np.asarray(data["val"]["seg"], np.float64)
    ytr = np.asarray(data["train"]["y"], int)
    filters = _filters(seg_tr, ytr)
    if arm == ARM_RIEMANN:
        tr, va, info = _riemann_pair(seg_tr, ytr, seg_va, filters)
        ztr, zva, meta = C21.causal_adapt(_tile(tr), _tile(va), 0.05)
        extra = {"tangent_keep": info["chosen"]}
    elif arm == ARM_PHASE:
        t_tr, v_tr = _phase_sequence(_phase_logpower(seg_tr, filters))
        t_va, v_va = _phase_sequence(_phase_logpower(seg_va, filters))
        ztr, zva, meta = C21.causal_adapt(t_tr, t_va, 0.05)
        v_tr, v_va, mu, std = _train_standardize(v_tr, v_va)
        ztr = np.concatenate([ztr, v_tr], axis=-1)
        zva = np.concatenate([zva, v_va], axis=-1)
        meta = dict(meta)
        meta["velocity_mean"] = mu
        meta["velocity_std"] = std
        extra = {}
    else:
        raise ValueError(arm)
    if ztr.shape[-1] != 128:
        raise RuntimeError(f"expected 128 sources, got {ztr.shape[-1]}")
    meta = dict(meta)
    meta.update(kind=arm, n_sources=128, reg=float(GAMMA), bands=[list(b) for b in BANDS8])
    meta.update(extra)
    return {
        "train": np.ascontiguousarray(ztr), "val": np.ascontiguousarray(zva),
        "ytrain": ytr, "yval": np.asarray(data["val"]["y"], int),
        "filters": filters, "standardize": meta,
    }


def _jsonable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def run_job(subject, arm, seed, kind="confirm", data=None, label=None, log=print):
    t0 = time.time()
    seal = None if kind == "transfer" else D.seal_or_stop()
    if data is None:
        data = D.load_t(subject)
    if kind == "confirm":
        packed = pack(data, arm)
    else:
        packed = data["packed"]
    g = prepare_split(subject, seed, ARM_SPLIT)
    xtr, _ = D._flat(packed, "train")
    if xtr.shape[1] != 128 or float(g["lr"].config.decay) != 1e-4:
        raise RuntimeError("the split-lake graph is not M38E Arm 1")
    sense = D.condition_sensory(g, xtr)
    cert0 = E.certificate_now(g)
    rho0 = free_row_mass(g)
    sym0 = E.symmetry_gap(g)
    if not cert0.get("certified") or sym0 != 0.0 or rho0 > RHO_CAP + 1e-8:
        raise RuntimeError(f"init checks failed rho={rho0} sym={sym0}")
    trained = _train_wta(g, packed, subject, seed, U, log)
    te, _ = F.evaluate(g, packed["val"], packed["yval"], packed["ytrain"])
    tr_sc, _ = F.evaluate(g, packed["train"], packed["ytrain"], packed["ytrain"])
    probes = _outlet_lda(g, packed)
    pred = te.pop("pred")
    tr_sc.pop("pred", None)
    from ep_eeg.m13_common import env_info, write_receipt
    rec = {
        "stage": "M38D", "protocol": "Tval" if kind == "confirm" else "T_to_E",
        "subject": int(subject), "arm": label or arm, "seed": int(seed), "U": U,
        "decay": float(g["lr"].config.decay),
        "standardize": _jsonable({k: v for k, v in packed["standardize"].items() if k != "tangent_keep"}),
        "tangent_keep": _jsonable(packed["standardize"].get("tangent_keep")),
        "cert_init": cert0, "row_mass_init": rho0, "symmetry_init": sym0,
        "sense_condition": sense, "train": trained, "test": te, "train_score": tr_sc,
        "probes": probes, "pred": pred, "y": np.asarray(packed["yval"]).tolist(),
        "symmetry_gap": E.symmetry_gap(g), "crashed": bool(trained["crashed"]),
        "certified_end": bool(trained["certified_end"]), "e_seal": seal, "env": env_info(),
        "data_sha256": hashlib.sha256(
            np.ascontiguousarray(packed["train"]).tobytes() + np.ascontiguousarray(packed["val"]).tobytes()
        ).hexdigest(),
        "wall_s": time.time() - t0, "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    folder = "confirm" if kind == "confirm" else "transfer"
    write_receipt(OUT / folder / f"{label or arm}_A{subject:02d}_s{seed}_U{U}.json", rec)
    log(f"DONE {rec['protocol']} acc={te['acc']:.4f}")
    return rec


def transfer_data(subject, arm):
    from eval.holdout import load_e_session
    from eval import preprocess as P
    from ep_eeg.data import _runs_T
    os.environ["EPEEG_GATE"] = "1"
    runs_t = _runs_T(subject)
    runs_e = [P.run_arrays(r) for r in load_e_session(subject, gate_token="STAGE_GATE")]
    pp = P.fit_preproc(runs_t)
    seg_t, y_t = P.epochs(runs_t, pp)
    seg_e, y_e = P.epochs(runs_e, pp)
    return {"train": {"seg": seg_t, "y": y_t}, "val": {"seg": seg_e, "y": y_e}, "arm": arm}


def _existing(kind, arm, subject, seed):
    path = OUT / kind / f"{arm}_A{int(subject):02d}_s{int(seed)}_U{U}.json"
    return path if path.is_file() else None


def _run_missing(arm, kind="confirm"):
    for seed in (0, 1, 2):
        for subject in range(1, 10):
            if _existing(kind, arm, subject, seed):
                print("exists", arm, subject, seed, flush=True)
                continue
            if kind == "transfer":
                raw = transfer_data(subject, arm)
                packed = pack(raw, arm)
                run_job(subject, arm, seed, kind="transfer", data={"packed": packed},
                        log=lambda m, arm=arm, s=subject, seed=seed: print(
                            f"[{arm} TtoE A{s:02d} s{seed}] {m}", flush=True))
            else:
                run_job(subject, arm, seed, log=lambda m, arm=arm, s=subject, seed=seed: print(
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
