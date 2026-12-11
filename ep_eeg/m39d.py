"""M39D: subwindow tangent coordinates added to M38E, or a 21-step time grid.

T-val is runs 0-3 train and runs 4-5 validation. The E session is loaded
only by run_transfer, after a T-val mean has beaten M38E.
"""
from __future__ import annotations
import argparse, hashlib, os, time, warnings

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("MNE_DATA", "/workspace/mne_data")

import numpy as np
from dataclasses import replace

from . import m20d as D
from . import m21c as C21
from . import m21e as E
from .m20c import BANDS8
from .m26e import EPS
from .m35e import GAMMA, fit_extremal, laplacian
from .m36e import RHO_CAP, free_row_mass
from .m37e import DECAY, phasic_of, _train_standardize, pack as pack_phasic, split_sensory
from .m36e import apply_wta
from eval.preprocess import SUB_STARTS, WIN_LEN

U = 1500
RIDGE = 1e-3
N_OFF = 4
ARM_TANGENT = "m39d_subwindow_tangent_on_m38e"
ARM_FINE = "m39d_half_stride_21_on_m38e"
ARMS = (ARM_TANGENT, ARM_FINE)
LINE = 0.7141203703703703
# int(round(k * 0.125 * 250)) for k = 0..20. Last window ends at sample 750.
SUB21 = (0, 31, 62, 94, 125, 156, 188, 219, 250, 281, 312, 344, 375, 406, 438, 469, 500, 531, 562, 594, 625)
OUT = D.ROOT / "receipts" / "M39D"


def _apply_sym(mats, func, clip=False):
    mats = 0.5 * (mats + np.swapaxes(mats, -1, -2))
    evals, evecs = np.linalg.eigh(mats)
    if clip:
        evals = np.maximum(evals, 1e-12)
    return np.einsum("...ij,...j,...kj->...ik", evecs, func(evals), evecs)


def matrix_log(mats):
    return _apply_sym(mats, np.log, clip=True)


def matrix_exp(mats):
    return _apply_sym(mats, np.exp, clip=False)


def fisher_order(x, y, k):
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
    scores = between / (within + 1e-12)
    order = np.lexsort((np.arange(len(scores)), -scores))
    return order[:k].astype(int), scores


def _tangent(spd, mean_log):
    mean = matrix_exp(mean_log)
    half = _apply_sym(mean, lambda ev: 1.0 / np.sqrt(np.maximum(ev, 1e-12)), clip=False)
    congr = np.einsum("ij,njk,kl->nil", half, spd, half)
    return matrix_log(congr)


def _offdiag(mats):
    idx = np.triu_indices(8, 1)
    return mats[:, idx[0], idx[1]]


def _window_logpower(seg_lap, filters, starts):
    n = len(seg_lap)
    out = np.zeros((n, len(starts), 64), np.float64)
    col = 0
    for b, (lo, hi) in enumerate(BANDS8):
        bp = D.bandpass(seg_lap, lo, hi)
        for row in range(8):
            w = filters[b, row]
            for t, s in enumerate(starts):
                proj = np.einsum("ncT,c->nT", bp[:, :, s:s + WIN_LEN], w)
                out[:, t, col] = np.log(EPS + np.mean(proj * proj, axis=-1))
            col += 1
    return out


def _phasic_pack(seg_tr, ytr, seg_va, starts):
    filters = fit_extremal(laplacian(np.asarray(seg_tr, np.float64)), np.asarray(ytr, int), BANDS8, reg=GAMMA)
    raw_tr = _window_logpower(laplacian(np.asarray(seg_tr, np.float64)), filters, starts)
    raw_va = _window_logpower(laplacian(np.asarray(seg_va, np.float64)), filters, starts)
    ztr, zva, meta = C21.causal_adapt(raw_tr, raw_va, 0.05)
    ptr, pva = phasic_of(ztr), phasic_of(zva)
    ptr, pva, mu, std = _train_standardize(ptr, pva)
    tr = np.concatenate([ztr, ptr], axis=-1)
    va = np.concatenate([zva, pva], axis=-1)
    meta = dict(meta)
    meta.update(phasic_mean=mu, phasic_std=std, n_sub=len(starts), n_sources=128, reg=float(GAMMA))
    return tr, va, filters, meta


def _sub_spd(bp, filters, starts):
    """(trials, n_sub, 8, 8) ridge-SPD in one band. bp is already band-passed."""
    blocks = []
    for s in starts:
        chunk = bp[:, :, s:s + WIN_LEN]
        chunk = chunk - chunk.mean(axis=-1, keepdims=True)
        cov = np.einsum("nct,ndt->ncd", chunk, chunk) / WIN_LEN
        spd = np.einsum("fc,ncd,gd->nfg", filters, cov, filters)
        spd = 0.5 * (spd + np.swapaxes(spd, -1, -2)) + RIDGE * np.eye(8)
        blocks.append(spd)
    return np.stack(blocks, axis=1)


def _tangent_block(seg_tr, ytr, seg_va, filters, starts):
    """(trials, n_sub, 32) off-diagonal tangent coordinates. Train mean and Fisher only."""
    lap_tr = laplacian(np.asarray(seg_tr, np.float64))
    lap_va = laplacian(np.asarray(seg_va, np.float64))
    y = np.asarray(ytr, int)
    chosen = []
    tr_cols, va_cols = [], []
    for b, (lo, hi) in enumerate(BANDS8):
        tr = _sub_spd(D.bandpass(lap_tr, lo, hi), filters[b], starts)
        va = _sub_spd(D.bandpass(lap_va, lo, hi), filters[b], starts)
        flat = tr.reshape(-1, 8, 8)
        mean_log = matrix_log(flat).mean(axis=0)
        def tang(spd):
            n, t = spd.shape[:2]
            return _tangent(spd.reshape(-1, 8, 8), mean_log).reshape(n, t, 8, 8)
        tr_t, va_t = tang(tr), tang(va)
        off_tr = _offdiag(tr_t.reshape(-1, 8, 8)).reshape(tr.shape[0], tr.shape[1], -1)
        off_va = _offdiag(va_t.reshape(-1, 8, 8)).reshape(va.shape[0], va.shape[1], -1)
        keep, scores = fisher_order(off_tr.mean(axis=1), y, N_OFF)
        chosen.append({"band": b, "keep": keep.tolist(), "scores": scores.tolist()})
        tr_cols.append(off_tr[:, :, keep])
        va_cols.append(off_va[:, :, keep])
    return np.concatenate(tr_cols, axis=-1), np.concatenate(va_cols, axis=-1), chosen


def prepare(subject, seed, n_src):
    init = 21000 + 100 * int(subject) + int(seed)
    g = C21.build_sources(init, int(n_src))
    g = split_sensory(g)
    g = apply_wta(g)
    g["leak"] = np.ones(g["n"], float)
    g["alpha"] = F_ALPHA()
    g["lr"].config = replace(g["lr"].config, decay=DECAY)
    g["arm_m39"] = n_src
    return g


def F_ALPHA():
    from .m22e import ALPHA_HALF
    return ALPHA_HALF


def pack(data, arm):
    seg_tr = np.asarray(data["train"]["seg"], np.float64)
    seg_va = np.asarray(data["val"]["seg"], np.float64)
    ytr = np.asarray(data["train"]["y"], int)
    if arm == ARM_TANGENT:
        base = pack_phasic(data, "m37e_m36e_wta_phasic_tonic_decay")
        filters = base["filters"]
        tr, va, chosen = _tangent_block(seg_tr, ytr, seg_va, filters, tuple(SUB_STARTS))
        ztr, zva, adapt = C21.causal_adapt(tr, va, 0.05)
        train = np.concatenate([base["train"], ztr], axis=-1)
        val = np.concatenate([base["val"], zva], axis=-1)
        meta = dict(base["standardize"])
        meta.update(kind=arm, n_sources=160, n_sub=11, tangent_adapt=adapt, tangent_keep=chosen, ridge=RIDGE)
        filters_out = filters
    elif arm == ARM_FINE:
        tr, va, filters_out, meta = _phasic_pack(seg_tr, ytr, seg_va, SUB21)
        train, val = tr, va
        meta = dict(meta)
        meta.update(kind=arm, bands=[list(b) for b in BANDS8])
    else:
        raise ValueError(arm)
    if train.shape[-1] != (160 if arm == ARM_TANGENT else 128):
        raise RuntimeError(f"width {train.shape[-1]}")
    return {
        "train": np.ascontiguousarray(train), "val": np.ascontiguousarray(val),
        "ytrain": ytr, "yval": np.asarray(data["val"]["y"], int),
        "filters": filters_out, "standardize": meta,
    }


def _nsub(packed):
    return int(packed["train"].shape[1])


def _refresh(g, X, nsub):
    if len(X) % nsub != 0:
        raise RuntimeError("training rows are not a whole number of trials")
    n = len(X) // nsub
    sources = np.asarray(X, float).reshape(n, nsub, g["ns"])
    big = g["big"].ravel()
    cache = np.zeros((len(X), len(big)))
    alpha = float(g["alpha"])
    for start in range(0, n, 32):
        sl = sources[start:start + 32]
        B = len(sl)
        h = np.zeros((B, len(big)))
        for t in range(nsub):
            drive = np.zeros((B, g["n"]))
            drive[:, :g["ns"]] = sl[:, t]
            if alpha != 0.0:
                drive[:, big] += alpha * h
            eq = E.equilibrate_energy(g, drive, budget=D.FREE_STEPS, tol=D.TOL)
            act = np.asarray(eq.state.activation)
            if not np.all(np.asarray(eq.converged) & np.all(np.isfinite(act), 1)):
                return None
            rows = np.arange(start, start + B) * nsub + t
            cache[rows] = act[:, big]
            h = act[:, big]
    return cache


def _previous(cache, indices, nsub):
    h = np.zeros((len(indices), cache.shape[1]))
    for k, i in enumerate(np.asarray(indices, int)):
        if int(i) % nsub == 0:
            continue
        h[k] = cache[int(i) - 1]
    return h


def _evaluate(g, sources, y, ytr):
    from eval.scoring import aggregate, fallback_class, score
    nsub = int(sources.shape[1])
    n = len(y)
    big = g["big"].ravel()
    A = np.zeros((n * nsub, g["n"]))
    OK = np.zeros(n * nsub, bool)
    alpha = float(g["alpha"])
    for start in range(0, n, 16):
        sl = sources[start:start + 16]
        B = len(sl)
        h = np.zeros((B, len(big)))
        for t in range(nsub):
            drive = np.zeros((B, g["n"]))
            drive[:, :g["ns"]] = sl[:, t]
            if alpha != 0.0:
                drive[:, big] += alpha * h
            eq = E.equilibrate_energy(g, drive, budget=D.EVAL_STEPS, tol=D.EVAL_TOL)
            act = np.asarray(eq.state.activation)
            rows = np.arange(start, start + B) * nsub + t
            A[rows] = act
            OK[rows] = np.asarray(eq.converged) & np.all(np.isfinite(act), 1)
            h = act[:, big]
    ok = OK.reshape(n, nsub)
    out_act = A[:, g["out"]].reshape(n, nsub, D.N_OUT)
    pred, _ = aggregate(out_act, ok, fallback_class(ytr))
    sc = score(y, pred, ok)
    pooled = D.trial_mean(out_act, ok)
    sc.update(D._margin_stats(pooled))
    from sklearn.metrics import confusion_matrix
    sc["confusion"] = confusion_matrix(y, pred, labels=[0, 1, 2, 3]).tolist()
    sc["pred"] = pred.tolist()
    feats = {
        "source": D.trial_mean(A[:, :g["ns"]].reshape(n, nsub, g["ns"]), ok),
        "small": D.trial_mean(A[:, g["small"].ravel()].reshape(n, nsub, -1), ok),
        "big": D.trial_mean(A[:, g["big"].ravel()].reshape(n, nsub, -1), ok),
    }
    return sc, feats, A.reshape(n, nsub, g["n"]), ok


def _train(g, packed, subject, seed, log):
    from cadence.learning import LearningPhaseError
    X, y = D._flat(packed, "train")
    nsub = _nsub(packed)
    rng = np.random.default_rng(24000 + 100 * int(subject) + int(seed))
    nb = max(1, len(X) // D.BATCH)
    refused = projections = refreshes = refresh_failures = 0
    slow, marks = [], []
    t0 = time.time()
    cache = np.zeros((len(X), len(g["big"].ravel())))
    perm = None
    for u in range(U):
        if u % nb == 0:
            fresh = _refresh(g, X, nsub)
            refreshes += 1
            if fresh is None:
                refresh_failures += 1
            else:
                cache = fresh
            perm = rng.permutation(len(X))
        sl = perm[(u % nb) * D.BATCH:(u % nb + 1) * D.BATCH]
        ts = time.time()
        try:
            h = _previous(cache, sl, nsub)
            drive = D.drive_of(g, X[np.asarray(sl, int)])
            if g["alpha"] != 0.0:
                drive[:, g["big"].ravel()] += float(g["alpha"]) * h
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                g["lr"].step(drive, y[sl])
            if D.project(g, free_cap=RHO_CAP):
                projections += 1
        except LearningPhaseError:
            refused += 1
        slow.append(time.time() - ts)
        if u + 1 == 20 and (float(np.median(slow)) > 8.0 or refused > 10):
            log(f"crash-stop u=20 refused={refused}")
            break
        if (u + 1) in (500, 1000) and len(slow) == u + 1:
            te, _, _, _ = _evaluate(g, packed["val"], packed["yval"], packed["ytrain"])
            marks.append({"u": u + 1, "acc": te["acc"], "kappa": te["kappa"]})
        if (u + 1) % 100 == 0 or u + 1 == U:
            log(f"u={u + 1} refused={refused} t={time.time() - t0:.0f}")
    return {
        "crashed": len(slow) < U, "refused": refused, "updates": len(slow),
        "projections": projections, "refreshes": refreshes, "refresh_failures": refresh_failures,
        "wall_s": time.time() - t0, "median_step_s": float(np.median(slow)) if slow else None,
        "checkpoints": marks, "certified_end": bool(E.certificate_now(g).get("certified")),
    }


def _probes(g, packed):
    te, feats, A, ok = _evaluate(g, packed["val"], packed["yval"], packed["ytrain"])
    tr_sc, tr_feats, Atr, oktr = _evaluate(g, packed["train"], packed["ytrain"], packed["ytrain"])
    probes = D.probes(tr_feats, packed["ytrain"], feats, packed["yval"])
    probes["outlet"] = D.lda_probe(
        D.trial_mean(Atr[:, :, g["out"]], oktr), packed["ytrain"],
        D.trial_mean(A[:, :, g["out"]], ok), packed["yval"])
    return te, tr_sc, probes


def _jsonable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items() if k != "tangent_keep"}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def run_job(subject, arm, seed, kind="confirm", data=None, log=print):
    t0 = time.time()
    seal = None if kind == "transfer" else D.seal_or_stop()
    if data is None:
        data = D.load_t(subject)
    packed = data["packed"] if kind == "transfer" else pack(data, arm)
    n_src = 160 if arm == ARM_TANGENT else 128
    g = prepare(subject, seed, n_src)
    xtr, _ = D._flat(packed, "train")
    if xtr.shape[1] != g["ns"]:
        raise RuntimeError(f"drive {xtr.shape[1]} != sources {g['ns']}")
    sense = D.condition_sensory(g, xtr)
    cert0 = E.certificate_now(g)
    rho0 = free_row_mass(g)
    sym0 = E.symmetry_gap(g)
    if not cert0.get("certified") or sym0 != 0.0 or rho0 > RHO_CAP + 1e-8:
        raise RuntimeError(f"init checks failed rho={rho0} sym={sym0}")
    trained = _train(g, packed, subject, seed, log)
    te, tr_sc, probes = _probes(g, packed)
    pred = te.pop("pred")
    tr_sc.pop("pred", None)
    from ep_eeg.m13_common import env_info, write_receipt
    rec = {
        "stage": "M39D", "protocol": "Tval" if kind == "confirm" else "T_to_E",
        "subject": int(subject), "arm": arm, "seed": int(seed), "U": U,
        "n_sub": _nsub(packed), "n_sources": int(g["ns"]), "decay": float(g["lr"].config.decay),
        "standardize": _jsonable(packed["standardize"]),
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
    write_receipt(OUT / folder / f"{arm}_A{subject:02d}_s{seed}_U{U}.json", rec)
    log(f"DONE {rec['protocol']} acc={te['acc']:.4f}")
    return rec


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
                from eval.holdout import load_e_session
                from eval import preprocess as P
                from ep_eeg.data import _runs_T
                os.environ["EPEEG_GATE"] = "1"
                runs_t = _runs_T(subject)
                runs_e = [P.run_arrays(r) for r in load_e_session(subject, gate_token="STAGE_GATE")]
                pp = P.fit_preproc(runs_t)
                seg_t, y_t = P.epochs(runs_t, pp)
                seg_e, y_e = P.epochs(runs_e, pp)
                raw = {"train": {"seg": seg_t, "y": y_t}, "val": {"seg": seg_e, "y": y_e}}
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
