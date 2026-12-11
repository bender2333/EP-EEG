"""M37D: pick gamma with a short EP run, and align covariances before R-CSP.

T-val uses runs 0-3 to train and runs 4-5 to score. The E session is loaded
only by run_transfer, after T-val, and those numbers are not used to pick gamma.
"""
from __future__ import annotations
import argparse, hashlib, json, os, time

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("MNE_DATA", "/workspace/mne_data")

import numpy as np

from . import m20d as D
from . import m21c as C21
from . import m21e as E
from . import m22e as F
from .m20c import BANDS8, csp_logpower
from .m35e import GAMMA, fit_extremal, laplacian
from .m36e import RHO_CAP, _outlet_lda, _train_wta, free_row_mass
from .m37e import phasic_of, _train_standardize, pack as pack_phasic
from .m38e import ARM_SPLIT, M37_MEAN, M37_SEEDS, prepare as prepare_split
from eval import preprocess as P

U = 1500
U_INNER = 400
GAMMAS = (0.02, 0.05, 0.10, 0.20)
BETA = 0.15
GAMMA_R = 0.05
EVAL_FLOOR = 1e-8
ARM_EP = "m37d_ep_cv_gamma_on_m38e"
ARM_EA = "m37d_aligned_rcsp_on_m38e"
ARMS = (ARM_EP, ARM_EA)
LINE = 0.7141203703703703
M37_LINE = 0.7102623456790123
OUT = D.ROOT / "receipts" / "M37D"
SELECT = OUT / "select"
PRIORS = OUT / "priors" / "aligned_cov.npz"
M38_SEEDS = [
    [0.7604166666666666, 0.5208333333333334, 0.875, 0.5625, 0.7083333333333334, 0.5, 0.8854166666666666, 0.78125, 0.8229166666666666],
    [0.7604166666666666, 0.5104166666666666, 0.8645833333333334, 0.6145833333333334, 0.6979166666666666, 0.4895833333333333, 0.875, 0.7916666666666666, 0.8229166666666666],
    [0.7916666666666666, 0.5416666666666666, 0.84375, 0.5833333333333334, 0.6979166666666666, 0.46875, 0.8854166666666666, 0.8229166666666666, 0.8020833333333334],
]
M38_MEAN = [0.7708333333333334, 0.5243055555555555, 0.8611111111111112, 0.5868055555555557, 0.7013888888888888,
            0.4861111111111111, 0.8819444444444443, 0.798611111111111, 0.8159722222222222]


def choose_gamma(scores):
    if set(scores) != set(GAMMAS):
        raise ValueError("scores must cover the preregistered grid")
    best = max(scores.values())
    tied = [g for g in GAMMAS if abs(scores[g] - best) <= 1e-12]
    tied.sort(key=lambda g: (abs(g - GAMMA), g))
    return float(tied[0])


def mean_trial_cov(seg):
    seg = np.asarray(seg, np.float64)
    if seg.ndim != 3 or seg.shape[1] != 22:
        raise ValueError("alignment expects (trials, 22, time)")
    x = seg - seg.mean(axis=2, keepdims=True)
    cov = np.einsum("nct,ndt->ncd", x, x) / x.shape[-1]
    mean = cov.mean(axis=0)
    return 0.5 * (mean + mean.T)


def whitener(cov, floor=EVAL_FLOOR):
    evals, evecs = np.linalg.eigh(0.5 * (cov + cov.T))
    scale = max(float(np.max(evals)), 1.0)
    evals = np.maximum(evals, floor * scale)
    inv_sqrt = (evecs * (1.0 / np.sqrt(evals))) @ evecs.T
    return 0.5 * (inv_sqrt + inv_sqrt.T)


def apply_white(seg, transform):
    return np.einsum("ij,njt->nit", transform, np.asarray(seg, np.float64))


def trace_norm(cov):
    cov = 0.5 * (np.asarray(cov, float) + np.asarray(cov, float).T)
    tr = float(np.trace(cov))
    if tr <= 0.0:
        raise RuntimeError("covariance trace is not positive")
    return cov / tr


def mix_prior(target, prior, beta=BETA, gamma=GAMMA_R):
    mixed = (1.0 - beta) * trace_norm(target) + beta * trace_norm(prior)
    return 0.5 * (mixed + mixed.T) + gamma * np.eye(mixed.shape[0])


def _cov_from_epochs(x):
    x = np.asarray(x, np.float64)
    flat = x.transpose(1, 0, 2).reshape(22, -1)
    flat = flat - flat.mean(axis=1, keepdims=True)
    return (flat @ flat.T) / flat.shape[1]


def _band_covs(seg, y):
    y = np.asarray(y, int)
    out = np.zeros((len(BANDS8), 8, 22, 22), float)
    lap = laplacian(np.asarray(seg, np.float64))
    for b, (lo, hi) in enumerate(BANDS8):
        xb = D.bandpass(lap, lo, hi)
        for c in range(4):
            on = y == c
            if int(on.sum()) == 0 or int((~on).sum()) == 0:
                raise RuntimeError(f"class {c} is missing")
            out[b, c] = trace_norm(_cov_from_epochs(xb[on]))
            out[b, 4 + c] = trace_norm(_cov_from_epochs(xb[~on]))
    return out


def _geig_pair(class_cov, rest_cov):
    from scipy.linalg import eigh
    a = 0.5 * (class_cov + class_cov.T)
    b = 0.5 * ((class_cov + rest_cov) + (class_cov + rest_cov).T)
    evals, evecs = eigh(a, b)
    if not np.all(np.isfinite(evals)):
        raise RuntimeError("CSP eigenproblem did not stay finite")
    return evecs[:, -1].copy(), evecs[:, 0].copy()


def _runs(subject):
    from ep_eeg.data import _runs_T
    runs = _runs_T(int(subject))
    if len(runs) != 6:
        raise RuntimeError("T session did not yield 6 runs")
    return runs


def _epochs(runs):
    pp = P.fit_preproc(runs)
    seg, y = P.epochs(runs, pp)
    return np.asarray(seg, np.float64), np.asarray(y, int)


def _features(seg_tr, ytr, seg_va, filters):
    raw_tr = csp_logpower(laplacian(np.asarray(seg_tr, np.float64)), filters, BANDS8)
    raw_va = csp_logpower(laplacian(np.asarray(seg_va, np.float64)), filters, BANDS8)
    ztr, zva, meta = C21.causal_adapt(raw_tr, raw_va, 0.05)
    ptr, pva = phasic_of(ztr), phasic_of(zva)
    ptr, pva, mu, std = _train_standardize(ptr, pva)
    meta = dict(meta)
    meta.update(phasic_mean=mu, phasic_std=std, kind="causal_ema_plus_phasic", n_sources=128)
    tr = np.ascontiguousarray(np.concatenate([ztr, ptr], axis=-1))
    va = np.ascontiguousarray(np.concatenate([zva, pva], axis=-1))
    if tr.shape[-1] != 128:
        raise RuntimeError(f"expected 128 sources, got {tr.shape[-1]}")
    return tr, va, meta


def _filters_gamma(seg, y, gamma):
    return fit_extremal(laplacian(np.asarray(seg, np.float64)), np.asarray(y, int), BANDS8, reg=float(gamma))


def _fit_ep(subject, seed, seg_tr, y_tr, seg_va, y_va, filters, updates, log):
    tr, va, meta = _features(seg_tr, y_tr, seg_va, filters)
    packed = {
        "train": tr, "val": va, "ytrain": np.asarray(y_tr, int), "yval": np.asarray(y_va, int),
        "filters": filters, "standardize": meta,
    }
    g = prepare_split(subject, seed, ARM_SPLIT)
    xtr, _ = D._flat(packed, "train")
    if xtr.shape[1] != 128 or float(g["lr"].config.decay) != 1e-4:
        raise RuntimeError("split-lake phasic graph is not the M38E arm")
    D.condition_sensory(g, xtr)
    cert0 = E.certificate_now(g)
    rho0 = free_row_mass(g)
    if not cert0.get("certified") or E.symmetry_gap(g) != 0.0 or rho0 > RHO_CAP + 1e-8:
        raise RuntimeError(f"init checks failed rho={rho0}")
    trained = _train_wta(g, packed, subject, seed, updates, log)
    if not trained["certified_end"] or E.symmetry_gap(g) != 0.0:
        raise RuntimeError("training left the certificate or the symmetry")
    return g, packed, trained, cert0, rho0


def _inner_accuracy(subject, seg_tr, y_tr, seg_ho, y_ho, gamma):
    filters = _filters_gamma(seg_tr, y_tr, gamma)
    g, packed, _, _, _ = _fit_ep(subject, 0, seg_tr, y_tr, seg_ho, y_ho, filters, U_INNER, lambda m: None)
    score, _ = F.evaluate(g, packed["val"], packed["yval"], packed["ytrain"])
    return float(score["acc"])


def select_gamma(subject):
    """Leave-one-run-out on T runs 0-3. Runs 4-5 and the E session are not read."""
    runs = _runs(subject)[:4]
    scores = {g: [] for g in GAMMAS}
    for hold in range(4):
        fit_runs = [runs[i] for i in range(4) if i != hold]
        seg_tr, y_tr = _epochs(fit_runs)
        seg_ho, y_ho = _epochs([runs[hold]])
        for gamma in GAMMAS:
            scores[gamma].append(_inner_accuracy(subject, seg_tr, y_tr, seg_ho, y_ho, gamma))
    means = {g: float(np.mean(v)) for g, v in scores.items()}
    return {
        "subject": int(subject), "gamma": choose_gamma(means), "U_inner": U_INNER, "seed": 0,
        "mean_acc": {str(g): means[g] for g in GAMMAS},
        "folds": {str(g): scores[g] for g in GAMMAS},
    }


def load_gamma(subject):
    path = SELECT / f"A{int(subject):02d}.json"
    if path.is_file():
        return json.loads(path.read_text())
    got = select_gamma(subject)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(got))
    tmp.replace(path)
    return got


def build_priors():
    """Full T session of each subject, whitened by that session, then trace-normalized."""
    covs = np.zeros((9, len(BANDS8), 8, 22, 22), float)
    for subject in range(1, 10):
        seg, y = _epochs(_runs(subject))
        white = apply_white(seg, whitener(mean_trial_cov(seg)))
        covs[subject - 1] = _band_covs(white, y)
    PRIORS.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PRIORS, covs=covs)
    return covs


def _load_priors():
    if not PRIORS.is_file():
        return build_priors()
    return np.load(PRIORS)["covs"]


def _rcsp_filters(seg_tr, y_tr, subject):
    covs = _load_priors()
    target = _band_covs(seg_tr, y_tr)
    others = np.arange(9) != (int(subject) - 1)
    prior = covs[others].mean(axis=0)
    filters = np.zeros((len(BANDS8), 8, 22), float)
    for b in range(len(BANDS8)):
        for c in range(4):
            hi, lo = _geig_pair(mix_prior(target[b, c], prior[b, c]), mix_prior(target[b, 4 + c], prior[b, 4 + c]))
            filters[b, 2 * c] = hi
            filters[b, 2 * c + 1] = lo
    return filters


def _align_pair(seg_tr, seg_va):
    transform = whitener(mean_trial_cov(seg_tr))
    return apply_white(seg_tr, transform), apply_white(seg_va, transform), transform


def pack_tval(data, arm, subject):
    seg_tr = np.asarray(data["train"]["seg"], np.float64)
    seg_va = np.asarray(data["val"]["seg"], np.float64)
    ytr = np.asarray(data["train"]["y"], int)
    if arm == ARM_EP:
        chosen = load_gamma(subject)
        gamma = float(chosen["gamma"])
        if abs(gamma - GAMMA) <= 1e-15:
            packed = pack_phasic(data, "m37e_m36e_wta_phasic_tonic_decay")
            packed = dict(packed)
            packed["gamma_select"] = chosen
            packed["standardize"] = dict(packed["standardize"])
            packed["standardize"]["reg"] = gamma
            return packed
        filters = _filters_gamma(seg_tr, ytr, gamma)
        tr, va, meta = _features(seg_tr, ytr, seg_va, filters)
        meta["reg"] = gamma
        return _packed(tr, va, ytr, data["val"]["y"], filters, meta, chosen)
    if arm != ARM_EA:
        raise ValueError(arm)
    aligned_tr, aligned_va, transform = _align_pair(seg_tr, seg_va)
    filters = _rcsp_filters(aligned_tr, ytr, subject)
    tr, va, meta = _features(aligned_tr, ytr, aligned_va, filters)
    meta.update(reg="aligned_rcsp", beta=BETA, gamma_ridge=GAMMA_R, align="euclidean")
    packed = _packed(tr, va, ytr, data["val"]["y"], filters, meta, None)
    packed["align_transform"] = transform
    return packed


def _packed(tr, va, ytr, yva, filters, meta, chosen):
    meta["bands"] = [list(b) for b in BANDS8]
    return {
        "train": tr, "val": va, "ytrain": np.asarray(ytr, int), "yval": np.asarray(yva, int),
        "filters": filters, "standardize": meta, "gamma_select": chosen,
    }


def _jsonable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items() if k != "align_transform"}
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def run_job(subject, arm, seed, kind="confirm", data=None, label=None, log=print):
    t0 = time.time()
    seal = None if kind == "transfer" else D.seal_or_stop()
    if data is None:
        data = D.load_t(subject)
    if kind == "confirm":
        packed = pack_tval(data, arm, subject)
    else:
        packed = data["packed"]
    g = prepare_split(subject, seed, ARM_SPLIT)
    xtr, _ = D._flat(packed, "train")
    if xtr.shape[1] != 128:
        raise RuntimeError("drive width is not 128")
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
        "stage": "M37D", "protocol": "Tval" if kind == "confirm" else "T_to_E",
        "subject": int(subject), "arm": label or arm, "seed": int(seed), "U": U,
        "decay": float(g["lr"].config.decay), "gamma_select": packed.get("gamma_select"),
        "beta": BETA if arm == ARM_EA else None,
        "gamma_ridge": GAMMA_R if arm == ARM_EA else None,
        "standardize": _jsonable(packed["standardize"]),
        "cert_init": cert0, "row_mass_init": rho0, "symmetry_init": sym0,
        "sense_condition": sense, "train": trained, "test": te, "train_score": tr_sc,
        "probes": probes, "pred": pred, "y": packed["yval"].tolist(),
        "symmetry_gap": E.symmetry_gap(g), "crashed": bool(trained["crashed"]),
        "certified_end": bool(trained["certified_end"]),
        "e_seal": seal, "env": env_info(),
        "data_sha256": hashlib.sha256(
            np.ascontiguousarray(packed["train"]).tobytes() + np.ascontiguousarray(packed["val"]).tobytes()
        ).hexdigest(),
        "wall_s": time.time() - t0, "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    folder = "confirm" if kind == "confirm" else "transfer"
    write_receipt(OUT / folder / f"{label or arm}_A{subject:02d}_s{seed}_U{U}.json", rec)
    log(f"DONE {rec['protocol']} acc={te['acc']:.4f}")
    return rec


def transfer_pack(subject, arm):
    """Train on all six T runs. Score the E session. Gamma stays the T-val choice."""
    from eval.holdout import load_e_session
    os.environ["EPEEG_GATE"] = "1"
    runs_t = _runs(subject)
    runs_e = [P.run_arrays(r) for r in load_e_session(subject, gate_token="STAGE_GATE")]
    seg_t, y_t = _epochs(runs_t)
    pp = P.fit_preproc(runs_t)
    seg_e, y_e = P.epochs(runs_e, pp)
    if arm == ARM_EP:
        chosen = load_gamma(subject)
        gamma = float(chosen["gamma"])
        filters = _filters_gamma(seg_t, y_t, gamma)
        tr, va, meta = _features(seg_t, y_t, seg_e, filters)
        meta["reg"] = gamma
        packed = _packed(tr, va, y_t, y_e, filters, meta, chosen)
    elif arm == "m38e_split_baseline":
        filters = _filters_gamma(seg_t, y_t, GAMMA)
        tr, va, meta = _features(seg_t, y_t, seg_e, filters)
        meta["reg"] = float(GAMMA)
        packed = _packed(tr, va, y_t, y_e, filters, meta, None)
        arm = ARM_EP
        packed["standardize"]["baseline"] = True
    elif arm == ARM_EA:
        aligned_t, aligned_e, _ = _align_pair(seg_t, seg_e)
        filters = _rcsp_filters(aligned_t, y_t, subject)
        tr, va, meta = _features(aligned_t, y_t, aligned_e, filters)
        meta.update(reg="aligned_rcsp", beta=BETA, gamma_ridge=GAMMA_R)
        packed = _packed(tr, va, y_t, y_e, filters, meta, None)
    else:
        raise ValueError(arm)
    return packed


def _existing(kind, arm, subject, seed):
    path = OUT / kind / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"
    return path if path.is_file() else None


def _run_missing(arm, kind="confirm"):
    for seed in (0, 1, 2):
        for subject in range(1, 10):
            if _existing(kind, arm if arm != "m38e_split_baseline" else ARM_EP, subject, seed) and kind == "confirm":
                print("exists", arm, subject, seed, flush=True)
                continue
            if kind == "transfer":
                tag = "baseline" if arm == "m38e_split_baseline" else arm
                if (OUT / "transfer" / f"{tag}_A{subject:02d}_s{seed}_U{U}.json").is_file():
                    print("exists", tag, subject, seed, flush=True)
                    continue
                graph_arm = ARM_EA if arm == ARM_EA else ARM_EP
                packed = transfer_pack(subject, arm)
                run_job(subject, graph_arm, seed, kind="transfer", data={"packed": packed}, label=tag,
                        log=lambda m, arm=tag, s=subject, seed=seed: print(
                            f"[{arm} TtoE A{s:02d} s{seed}] {m}", flush=True))
            else:
                run_job(subject, arm, seed, log=lambda m, arm=arm, s=subject, seed=seed: print(
                    f"[{arm} A{s:02d} s{seed}] {m}", flush=True))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--select", action="store_true")
    ap.add_argument("--priors", action="store_true")
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--transfer", choices=("baseline", ARM_EP, ARM_EA))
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
    if a.transfer:
        arm = {"baseline": "m38e_split_baseline", ARM_EP: ARM_EP, ARM_EA: ARM_EA}[a.transfer]
        _run_missing(arm, kind="transfer")
        return
    if a.all:
        for arm in ARMS:
            _run_missing(arm)
        return
    if a.arm is None:
        ap.error("choose a command")
    _run_missing(a.arm)


if __name__ == "__main__":
    main()
