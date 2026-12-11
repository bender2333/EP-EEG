"""M36D: per-subject gamma from train-only inner CV, and a cross-subject CSP prior.

Both arms are the M37E phasic outlet. The inner CV and the prior use T
sessions only. Runs 4-5 of the target subject are not used to choose gamma,
beta, or a covariance.
"""
from __future__ import annotations
import argparse, hashlib, json, os, time

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np

from . import m20d as D
from . import m21c as C21
from . import m21e as E
from . import m37e as M
from .m20c import BANDS8, csp_logpower
from .m35e import fit_extremal, laplacian
from .m36e import GAMMA, LAM, free_row_mass
from eval import preprocess as P

U = 1500
GAMMAS = (0.0, 0.01, 0.05, 0.15)
BETA = 0.15
GAMMA_R = 0.02
ARM_CV = "m36d_inner_cv_gamma_on_m37e"
ARM_RCSP = "m36d_cross_subject_rcsp_on_m37e"
ARMS = (ARM_CV, ARM_RCSP)
LINE = 0.7102623456790123
OUT = D.ROOT / "receipts" / "M36D"
SELECT = OUT / "select"
PRIORS = OUT / "priors" / "t_cov.npz"


def choose_gamma(scores):
    """Max mean inner accuracy. Ties go to the value closest to 0.05, then the smaller one."""
    if set(scores) != set(GAMMAS):
        raise ValueError("scores must cover the preregistered grid")
    best = max(scores.values())
    tied = [g for g in GAMMAS if abs(scores[g] - best) <= 1e-12]
    tied.sort(key=lambda g: (abs(g - GAMMA), g))
    return float(tied[0])


def trace_norm(cov):
    cov = 0.5 * (np.asarray(cov, float) + np.asarray(cov, float).T)
    tr = float(np.trace(cov))
    if tr <= 0.0:
        raise RuntimeError("covariance trace is not positive")
    return cov / tr


def mix_prior(target, prior, beta=BETA, gamma=GAMMA_R):
    mixed = (1.0 - beta) * trace_norm(target) + beta * trace_norm(prior)
    mixed = mixed + gamma * np.eye(mixed.shape[0])
    return 0.5 * (mixed + mixed.T)


def _geig_pair(class_cov, rest_cov):
    from scipy.linalg import eigh
    a = 0.5 * (class_cov + class_cov.T)
    b = 0.5 * ((class_cov + rest_cov) + (class_cov + rest_cov).T)
    evals, evecs = eigh(a, b)
    if not np.all(np.isfinite(evals)):
        raise RuntimeError("CSP eigenproblem did not stay finite")
    return evecs[:, -1].copy(), evecs[:, 0].copy()


def _cov_from_epochs(x):
    """x is (trials, 22, time). Center over time, then the second moment."""
    x = np.asarray(x, np.float64)
    if x.ndim != 3 or x.shape[1] != 22:
        raise ValueError("covariance expects (trials, 22, time)")
    flat = x.transpose(1, 0, 2).reshape(22, -1)
    flat = flat - flat.mean(axis=1, keepdims=True)
    return (flat @ flat.T) / flat.shape[1]


def _subject_band_covs(seg, y):
    """Trace-normalized class and rest covariances. seg is already Laplacian."""
    y = np.asarray(y, int)
    out = np.zeros((len(BANDS8), 8, 22, 22), float)
    for b, (lo, hi) in enumerate(BANDS8):
        xb = D.bandpass(seg, lo, hi)
        for c in range(4):
            on = y == c
            if int(on.sum()) == 0 or int((~on).sum()) == 0:
                raise RuntimeError(f"class {c} is missing from a covariance fold")
            out[b, c] = trace_norm(_cov_from_epochs(xb[on]))
            out[b, 4 + c] = trace_norm(_cov_from_epochs(xb[~on]))
    return out


def _epochs(runs):
    pp = P.fit_preproc(runs)
    seg, y = P.epochs(runs, pp)
    return np.asarray(seg, np.float64), np.asarray(y, int)


def _runs(subject):
    from ep_eeg.data import _runs_T
    runs = _runs_T(int(subject))
    if len(runs) != 6:
        raise RuntimeError("T session did not yield 6 runs")
    for i, run in enumerate(runs):
        if len(run[3]) != 48:
            raise RuntimeError(f"run {i} has {len(run[3])} trials, expected 48")
    return runs


def _features(seg_tr, ytr, seg_va, filters):
    seg_tr = np.asarray(seg_tr, np.float64)
    seg_va = np.asarray(seg_va, np.float64)
    raw_tr = csp_logpower(laplacian(seg_tr), filters, BANDS8)
    raw_va = csp_logpower(laplacian(seg_va), filters, BANDS8)
    ztr, zva, meta = C21.causal_adapt(raw_tr, raw_va, LAM)
    ptr, pva = M.phasic_of(ztr), M.phasic_of(zva)
    ptr, pva, mu, std = M._train_standardize(ptr, pva)
    meta = dict(meta)
    meta["phasic_mean"] = mu
    meta["phasic_std"] = std
    meta["kind"] = "causal_ema_plus_phasic"
    meta["n_sources"] = 128
    tr = np.ascontiguousarray(np.concatenate([ztr, ptr], axis=-1))
    va = np.ascontiguousarray(np.concatenate([zva, pva], axis=-1))
    if tr.shape[-1] != 128:
        raise RuntimeError(f"expected 128 sources, got {tr.shape[-1]}")
    return tr, va, meta


def _filters_gamma(seg, y, gamma):
    return fit_extremal(laplacian(np.asarray(seg, np.float64)), np.asarray(y, int), BANDS8, reg=float(gamma))


def _fold_accuracy(seg_tr, y_tr, seg_ho, y_ho, gamma):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.metrics import accuracy_score
    filters = _filters_gamma(seg_tr, y_tr, gamma)
    tr, ho, _ = _features(seg_tr, y_tr, seg_ho, filters)
    clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    clf.fit(tr.mean(axis=1), np.asarray(y_tr, int))
    pred = clf.predict(ho.mean(axis=1))
    return float(accuracy_score(np.asarray(y_ho, int), pred))


def select_gamma(subject):
    """Leave-one-run-out on T runs 0-3. Runs 4-5 are not read."""
    runs = _runs(subject)[:4]
    scores = {g: [] for g in GAMMAS}
    for hold in range(4):
        fit_runs = [runs[i] for i in range(4) if i != hold]
        seg_tr, y_tr = _epochs(fit_runs)
        seg_ho, y_ho = _epochs([runs[hold]])
        for gamma in GAMMAS:
            scores[gamma].append(_fold_accuracy(seg_tr, y_tr, seg_ho, y_ho, gamma))
    means = {g: float(np.mean(v)) for g, v in scores.items()}
    chosen = choose_gamma(means)
    return {
        "subject": int(subject), "gamma": chosen,
        "mean_acc": {str(g): means[g] for g in GAMMAS},
        "folds": {str(g): scores[g] for g in GAMMAS},
        "grid": list(GAMMAS), "tie_break": "closest to 0.05, then smaller",
    }


def _select_path(subject):
    return SELECT / f"A{int(subject):02d}.json"


def load_gamma(subject):
    path = _select_path(subject)
    if not path.is_file():
        got = select_gamma(subject)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(got))
        tmp.replace(path)
        return got
    return json.loads(path.read_text())


def build_priors():
    """Trace-normalized T-session covariances for all 9 subjects. No E session."""
    covs = np.zeros((9, len(BANDS8), 8, 22, 22), float)
    for subject in range(1, 10):
        seg, y = _epochs(_runs(subject))
        covs[subject - 1] = _subject_band_covs(laplacian(seg), y)
    PRIORS.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PRIORS, covs=covs, bands=np.asarray(BANDS8, float))
    return covs


def _load_priors():
    if not PRIORS.is_file():
        return build_priors()
    return np.load(PRIORS)["covs"]


def _rcsp_filters(seg_tr, y_tr, subject):
    covs = _load_priors()
    target = _subject_band_covs(laplacian(np.asarray(seg_tr, np.float64)), y_tr)
    others = np.arange(9) != (int(subject) - 1)
    if int(others.sum()) != 8:
        raise RuntimeError("the prior must leave out exactly one subject")
    prior = covs[others].mean(axis=0)
    filters = np.zeros((len(BANDS8), 8, 22), float)
    for b in range(len(BANDS8)):
        for c in range(4):
            sc = mix_prior(target[b, c], prior[b, c])
            sr = mix_prior(target[b, 4 + c], prior[b, 4 + c])
            hi, lo = _geig_pair(sc, sr)
            filters[b, 2 * c] = hi
            filters[b, 2 * c + 1] = lo
    return filters


def pack(data, arm, subject):
    seg_tr = np.asarray(data["train"]["seg"], np.float64)
    seg_va = np.asarray(data["val"]["seg"], np.float64)
    ytr = np.asarray(data["train"]["y"], int)
    if arm == ARM_CV:
        chosen = load_gamma(subject)
        gamma = float(chosen["gamma"])
        if abs(gamma - GAMMA) <= 1e-15:
            packed = M.pack(data, M.ARM_PH)
            packed = dict(packed)
            packed["gamma_select"] = chosen
            packed["standardize"] = dict(packed["standardize"])
            packed["standardize"]["reg"] = gamma
            return packed
        filters = _filters_gamma(seg_tr, ytr, gamma)
        tr, va, meta = _features(seg_tr, ytr, seg_va, filters)
        meta["reg"] = gamma
        meta["bands"] = [list(b) for b in BANDS8]
        return {
            "train": tr, "val": va, "ytrain": ytr,
            "yval": np.asarray(data["val"]["y"], int),
            "filters": filters, "standardize": meta, "gamma_select": chosen,
        }
    if arm != ARM_RCSP:
        raise ValueError(arm)
    filters = _rcsp_filters(seg_tr, ytr, subject)
    tr, va, meta = _features(seg_tr, ytr, seg_va, filters)
    meta["reg"] = "rcsp"
    meta["beta"] = BETA
    meta["gamma_ridge"] = GAMMA_R
    meta["bands"] = [list(b) for b in BANDS8]
    meta["prior"] = "other8_full_T_trace_norm"
    return {
        "train": tr, "val": va, "ytrain": ytr,
        "yval": np.asarray(data["val"]["y"], int),
        "filters": filters, "standardize": meta, "gamma_select": None,
    }


def run_job(subject, arm, seed, log=print):
    t0 = time.time()
    seal = D.seal_or_stop()
    data = D.load_t(subject)
    packed = pack(data, arm, subject)
    g = M.prepare(subject, seed, M.ARM_PH)
    xtr, _ = D._flat(packed, "train")
    if xtr.shape[1] != 128 or g["ns"] != 128:
        raise RuntimeError("M37E phasic width is 128")
    if float(g["lr"].config.decay) != M.DECAY:
        raise RuntimeError("decay was not set")
    sense = D.condition_sensory(g, xtr)
    cert0 = E.certificate_now(g)
    sym0 = E.symmetry_gap(g)
    rho0 = free_row_mass(g)
    if not cert0.get("certified") or sym0 != 0.0 or rho0 > M.RHO_CAP + 1e-8:
        raise RuntimeError(f"init checks failed rho={rho0} sym={sym0}")
    from . import m22e as F
    tr = M._train_wta(g, packed, subject, seed, U, log)
    te, _ = F.evaluate(g, packed["val"], packed["yval"], packed["ytrain"])
    tr_sc, _ = F.evaluate(g, packed["train"], packed["ytrain"], packed["ytrain"])
    from .m36e import _outlet_lda
    probes = _outlet_lda(g, packed)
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
    rec = {
        "stage": "M36D", "split": "val", "subject": int(subject), "arm": arm, "seed": int(seed),
        "U": U, "alpha": float(g["alpha"]), "n_sources": 128,
        "decay": float(g["lr"].config.decay),
        "gamma_select": packed.get("gamma_select"),
        "beta": BETA if arm == ARM_RCSP else None,
        "gamma_ridge": GAMMA_R if arm == ARM_RCSP else None,
        "standardize": M._jsonable(packed["standardize"]),
        "cert_init": cert0, "symmetry_init": sym0, "row_mass_init": rho0,
        "sense_condition": sense, "train": tr, "test": te, "train_score": tr_sc,
        "probes": probes, "pred": pred, "y": packed["yval"].tolist(),
        "symmetry_gap": E.symmetry_gap(g),
        "data_sha256": hashlib.sha256(
            np.ascontiguousarray(packed["train"]).tobytes()
            + np.ascontiguousarray(packed["val"]).tobytes()
        ).hexdigest(),
        "e_seal": seal, "env": env_info(), "weights": str(wpath.relative_to(D.ROOT)),
        "wall_s": time.time() - t0, "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "crashed": bool(tr["crashed"]), "certified_end": bool(tr["certified_end"]),
    }
    write_receipt(OUT / "confirm" / f"{arm}_A{subject:02d}_s{seed}_U{U}.json", rec)
    log(f"DONE acc={te['acc']:.4f} sym={rec['symmetry_gap']}")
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
    ap.add_argument("--select", action="store_true")
    ap.add_argument("--priors", action="store_true")
    a = ap.parse_args(argv)
    if a.select:
        for subject in range(1, 10):
            got = load_gamma(subject)
            print(subject, got["gamma"], got["mean_acc"], flush=True)
        return
    if a.priors:
        build_priors()
        print("priors", PRIORS, flush=True)
        return
    if a.all:
        for arm in ARMS:
            _run_missing(arm)
        return
    if a.arm is None:
        ap.error("--arm, --all, --select, or --priors")
    _run_missing(a.arm)


if __name__ == "__main__":
    main()
