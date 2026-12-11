"""M42E: refine the CSP filters with the EP sensory contrast.

The symmetric graph is unchanged. Spatial filters sit outside it.
This file does not load a BCI IV-2a E session.
"""
from __future__ import annotations
import argparse, json, os, time, warnings

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("MNE_DATA", "/workspace/mne_data")

import numpy as np

from . import m20c as C20
from . import m20d as D
from . import m21c as C21
from . import m21e as E
from . import m22e as F
from .m26e import EPS
from .m35e import laplacian
from .m36e import RHO_CAP, _outlet_lda, free_row_mass, sign_flip
from .m37e import DECAY, _train_standardize, pack as pack_phasic, phasic_of, split_sensory
from .m38e import ARM_SPLIT, M37_MEAN, M37_SEEDS, prepare as prepare_m38

U = 1500
FREEZE_UNTIL = 750
ETA_W = 0.01
LAMBDA_W = 0.001
LINE = 0.7102623456790123
M38_LINE = 0.7141203703703703
SOURCE_LDA_REF = 0.7222222222222222
E_REF = 0.726980
CROWN_P = 0.05
ARM_JOINT = "m42e_joint_spatial_u1500"
ARM_WARM = "m42e_warmup750_spatial_u1500"
ARMS = (ARM_JOINT, ARM_WARM)
N_SRC = 128
N_FILT = 64
OUT = D.ROOT / "receipts" / "M42E"
M38_SEEDS = [
    [0.7604166666666666, 0.5208333333333334, 0.875, 0.5625, 0.7083333333333334, 0.5, 0.8854166666666666, 0.78125, 0.8229166666666666],
    [0.7604166666666666, 0.5104166666666666, 0.8645833333333334, 0.6145833333333334, 0.6979166666666666, 0.4895833333333333, 0.875, 0.7916666666666666, 0.8229166666666666],
    [0.7916666666666666, 0.5416666666666666, 0.84375, 0.5833333333333334, 0.6979166666666666, 0.46875, 0.8854166666666666, 0.8229166666666666, 0.8020833333333334],
]
M38_MEAN = [0.7708333333333334, 0.5243055555555555, 0.8611111111111112, 0.5868055555555557, 0.7013888888888888,
            0.4861111111111111, 0.8819444444444443, 0.798611111111111, 0.8159722222222222]


def prepare(subject, seed):
    g = prepare_m38(subject, seed, ARM_SPLIT)
    if int(g["ns"]) != N_SRC or float(g["lr"].config.decay) != DECAY:
        raise RuntimeError("graph is not the M38E even/odd graph")
    return g


def cache_subwindows(seg):
    from eval.preprocess import subwindows
    seg = laplacian(np.asarray(seg, np.float64))
    return [np.asarray(subwindows(D.bandpass(seg, lo, hi)), np.float64) for lo, hi in C20.BANDS8]


def logpowers(sws, W):
    parts = []
    for b, sw in enumerate(sws):
        proj = np.einsum("nict,kc->nkit", sw, W[b], optimize=True)
        power = np.mean(proj * proj, axis=-1)
        parts.append(np.log(EPS + power).transpose(0, 2, 1))
    return np.ascontiguousarray(np.concatenate(parts, axis=-1))


def featurize(sws_tr, sws_va, W):
    raw_tr = logpowers(sws_tr, W)
    raw_va = logpowers(sws_va, W)
    ztr, zva, info = C21.causal_adapt(raw_tr, raw_va, 0.05)
    ptr, pva = phasic_of(ztr), phasic_of(zva)
    ptr, pva, mu, std_ph = _train_standardize(ptr, pva)
    train = np.ascontiguousarray(np.concatenate([ztr, ptr], axis=-1))
    val = np.ascontiguousarray(np.concatenate([zva, pva], axis=-1))
    if train.shape[-1] != N_SRC:
        raise RuntimeError(f"feature width {train.shape[-1]}")
    return train, val, np.asarray(info["std"], float), np.asarray(std_ph, float)


def dlog_band(sw_trial, W_band):
    """Derivative of log-power for one trial. Shape (filters, subwindows, channels)."""
    proj = np.einsum("ict,kc->kit", sw_trial, W_band, optimize=True)
    power = np.mean(proj * proj, axis=-1)
    grad = np.einsum("kit,ict->kic", proj, sw_trial, optimize=True) * (2.0 / sw_trial.shape[-1])
    grad /= (EPS + power)[..., None]
    return grad


def feature_contrast(g, eff, nc):
    dj = np.zeros((nc.shape[0], g["ns"]), float)
    sense = np.asarray(g["path"]) == D.PATHS["sense"]
    pre, post = g["pre"], g["post"]
    for e in np.flatnonzero(sense):
        j, p = int(pre[e]), int(post[e])
        if j < g["ns"]:
            dj[:, j] += eff[e] * nc[:, p]
    return dj


def spatial_gradient(W, sws, indices, dj, std_tonic, std_phasic):
    nsub = sws[0].shape[1]
    gW = np.zeros_like(W)
    trials = {}
    for row, i in enumerate(np.asarray(indices, int)):
        tr, t = divmod(int(i), nsub)
        trials.setdefault(tr, []).append((row, t))
    for tr, rows in trials.items():
        dlogs = [dlog_band(sws[b][tr], W[b]) for b in range(len(sws))]
        for row, t in rows:
            for k in range(N_FILT):
                b, f = divmod(k, 8)
                dz = dlogs[b][f, t] / std_tonic[k]
                gW[b, f] += dj[row, k] * dz
                if t > 0:
                    dz_ph = (dlogs[b][f, t] - dlogs[b][f, t - 1]) / std_tonic[k] / std_phasic[k]
                    gW[b, f] += dj[row, 64 + k] * dz_ph
    gW /= max(len(indices), 1)
    return gW


def apply_spatial(W, gW, W0):
    step = gW - LAMBDA_W * (W - W0)
    out = W + ETA_W * step
    n0 = np.linalg.norm(W0, axis=-1, keepdims=True)
    n = np.linalg.norm(out, axis=-1, keepdims=True)
    out *= n0 / np.maximum(n, 1e-12)
    return out


def _source_lda(train, ytr, val, yva):
    return D.lda_probe(train.mean(axis=1), ytr, val.mean(axis=1), yva)


def _train(g, sws_tr, sws_va, ytr, yva, W0, subject, seed, freeze_until, log):
    from cadence.learning import LearningPhaseError
    W = W0.copy()
    X, _, std_t, std_p = featurize(sws_tr, sws_va, W)
    flat = X.reshape(-1, N_SRC)
    y = np.repeat(ytr, X.shape[1])
    rng = np.random.default_rng(24000 + 100 * int(subject) + int(seed))
    nb = max(1, len(flat) // D.BATCH)
    refused = projections = refreshes = 0
    slow = []
    beta = float(g["lr"].config.beta)
    span = 2.0 * beta
    cache = np.zeros((len(flat), len(g["big"].ravel())))
    perm = None
    W_feat = W.copy()
    t0 = time.time()
    for u in range(U):
        if u % nb == 0:
            # The drive and its Jacobian stay on this W until the next pass.
            W_feat = W.copy()
            X, _, std_t, std_p = featurize(sws_tr, sws_va, W_feat)
            flat = X.reshape(-1, N_SRC)
            fresh = F.refresh_cache(g, flat)
            refreshes += 1
            if fresh is not None:
                cache = fresh
            perm = rng.permutation(len(flat))
        sl = perm[(u % nb) * D.BATCH:(u % nb + 1) * D.BATCH]
        h = E._cache_previous(cache, sl)
        drive = E.carry_drive(g, flat, sl, h)
        eff_before = np.asarray(g["lr"].brain.efficacy, float).copy()
        ts = time.time()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                learned, _report = g["lr"].step(drive, y[sl])
            if D.project(g, free_cap=RHO_CAP):
                projections += 1
            moved = True
        except LearningPhaseError:
            refused += 1
            moved = False
        slow.append(time.time() - ts)
        step = u + 1
        if step == 20 and (float(np.median(slow)) > 8.0 or refused > 10):
            log(f"crash-stop u=20 refused={refused}")
            break
        if moved and learned.opposite is not None and step > int(freeze_until):
            sp = np.asarray(learned.nudged.activation)
            sm = np.asarray(learned.opposite.activation)
            nc = (sp - sm) / span
            dj = feature_contrast(g, eff_before, nc)
            gW = spatial_gradient(W_feat, sws_tr, sl, dj, std_t, std_p)
            if not np.isfinite(gW).all():
                raise RuntimeError("spatial gradient is not finite")
            W = apply_spatial(W, gW, W0)
        if step % 100 == 0 or step == U:
            log(f"u={step} refused={refused} t={time.time() - t0:.0f}")
    return W, {
        "crashed": len(slow) < U, "refused": refused, "updates": len(slow),
        "projections": projections, "refreshes": refreshes,
        "wall_s": time.time() - t0, "median_step_s": float(np.median(slow)) if slow else None,
        "certified_end": bool(E.certificate_now(g).get("certified")),
        "symmetry_end": E.symmetry_gap(g),
    }


def valid_score(rec):
    if rec.get("crashed"):
        return False
    if not rec.get("cert_init", {}).get("certified", False):
        return False
    if not rec.get("cert_end", {}).get("certified", False):
        return False
    if rec.get("symmetry_gap") != 0.0 or rec.get("symmetry_init") != 0.0:
        return False
    if float(rec.get("row_mass_init", 9.0)) > RHO_CAP + 1e-8:
        return False
    test = rec.get("test") or {}
    if test.get("settle_rate", 0) != 1.0:
        return False
    updates = max(int(rec.get("train", {}).get("updates", 1)), 1)
    if rec.get("train", {}).get("refused", 0) / updates > 0.02:
        return False
    return True


def run_job(subject, arm, seed):
    import hashlib
    from ep_eeg.m13_common import env_info, write_receipt
    t0 = time.time()
    seal = D.seal_or_stop()
    log = lambda m, a=arm, s=subject, seed=seed: print(f"[{a} A{s:02d} s{seed}] {m}", flush=True)
    data = D.load_t(subject)
    packed0 = pack_phasic(data, "m37e_m36e_wta_phasic_tonic_decay")
    W0 = np.asarray(packed0["filters"], float).copy()
    sws_tr = cache_subwindows(data["train"]["seg"])
    sws_va = cache_subwindows(data["val"]["seg"])
    xtr, xva, _, _ = featurize(sws_tr, sws_va, W0)
    if xtr.shape != packed0["train"].shape or not np.allclose(xtr, packed0["train"], atol=1e-8, rtol=1e-6):
        raise RuntimeError("rebuilt features do not match the M38E pack")
    ytr = np.asarray(packed0["ytrain"], int)
    yva = np.asarray(packed0["yval"], int)
    initial_lda = _source_lda(xtr, ytr, xva, yva)
    g = prepare(subject, seed)
    flat0, _ = D._flat({"train": xtr, "ytrain": ytr}, "train")
    sense = D.condition_sensory(g, flat0)
    cert0 = E.certificate_now(g)
    sym0 = E.symmetry_gap(g)
    rho0 = free_row_mass(g)
    if not cert0.get("certified") or sym0 != 0.0 or rho0 > RHO_CAP + 1e-8:
        raise RuntimeError(f"init checks failed rho={rho0} sym={sym0}")
    freeze = 0 if arm == ARM_JOINT else FREEZE_UNTIL
    if arm not in ARMS:
        raise ValueError(arm)
    W, tr = _train(g, sws_tr, sws_va, ytr, yva, W0, subject, seed, freeze, log)
    xtr, xva, _, _ = featurize(sws_tr, sws_va, W)
    packed = {"train": xtr, "val": xva, "ytrain": ytr, "yval": yva, "filters": W}
    wpath = OUT / "weights" / f"{arm}_A{int(subject):02d}_s{int(seed)}_U{U}.npz"
    wpath.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        wpath, eff=np.asarray(g["lr"].brain.efficacy, float),
        bias=np.asarray(g["lr"].brain.bias, float),
        spatial=W, spatial0=W0,
    )
    rec = {
        "stage": "M42E", "kind": "confirm", "arm": arm, "subject": int(subject), "seed": int(seed),
        "U": U, "freeze_until": int(freeze), "eta_w": ETA_W, "lambda_w": LAMBDA_W,
        "alpha": float(g["alpha"]), "n_sources": int(g["ns"]), "decay": float(g["lr"].config.decay),
        "cert_init": cert0, "symmetry_init": sym0, "row_mass_init": rho0, "sense_condition": sense,
        "train": tr, "crashed": bool(tr["crashed"]),
        "cert_end": {"certified": bool(tr["certified_end"])}, "symmetry_gap": tr["symmetry_end"],
        "initial_source_lda": initial_lda, "weights": str(wpath.relative_to(D.ROOT)), "e_seal": seal,
    }
    if not tr["crashed"]:
        te, _ = F.evaluate(g, xva, yva, ytr)
        pred = te.pop("pred")
        probes = _outlet_lda(g, packed)
        tr_sc, _ = F.evaluate(g, xtr, ytr, ytr)
        tr_sc.pop("pred", None)
        rec.update({
            "test": te, "train_score": tr_sc, "pred": pred, "y": yva.tolist(), "probes": probes,
            "final_source_lda": probes["source"],
            "data_sha256": hashlib.sha256(np.ascontiguousarray(xtr).tobytes() + np.ascontiguousarray(xva).tobytes()).hexdigest(),
        })
    from ep_eeg.m13_common import env_info as _env
    rec["env"] = _env()
    rec["wall_s"] = time.time() - t0
    rec["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    path = OUT / "confirm" / f"{arm}_A{int(subject):02d}_s{int(seed)}_U{U}.json"
    write_receipt(path, rec)
    acc = None if "test" not in rec else rec["test"]["acc"]
    log(f"DONE acc={acc} -> {path}")
    _ledger(rec)
    return rec


def _ledger(rec):
    path = D.ROOT / "results.tsv"
    test = rec.get("test") or {}
    status = "crash" if rec.get("crashed") or not valid_score(rec) else "confirm"
    row = (f"{rec.get('env', {}).get('commit', 'unknown')}\tM42E\t{rec['arm']}\t"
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
        if rec is None or not valid_score(rec):
            return None
        accs.append(float(rec["test"]["acc"]))
    return accs


def _means(arm):
    rows = []
    for seed in (0, 1, 2):
        got = _nine(arm, seed)
        if got is None:
            return None
        rows.append(got)
    return np.mean(np.asarray(rows, float), axis=0)


def paired(arm):
    out = {"arm": arm, "seeds": {}, "crown": False, "beats_m38": False, "source_lda_above_ref": False}
    for seed in (0, 1, 2):
        got = _nine(arm, seed)
        if got is None:
            out["seeds"][str(seed)] = None
            continue
        acc = np.asarray(got, float)
        out["seeds"][str(seed)] = {
            "acc": got, "mean": float(acc.mean()),
            "versus_m37": sign_flip(acc - np.asarray(M37_SEEDS[seed], float)),
            "versus_m38": sign_flip(acc - np.asarray(M38_SEEDS[seed], float)),
        }
    means = _means(arm)
    if means is None:
        out["three_seed"] = {"ready": False}
        return out
    versus = sign_flip(means - np.asarray(M37_MEAN, float))
    grand = float(means.mean())
    src = []
    for seed in (0, 1, 2):
        for subject in range(1, 10):
            rec = _load(arm, subject, seed)
            src.append(float(rec["final_source_lda"]["acc_val"]))
    src_mean = float(np.mean(src))
    out["three_seed"] = {
        "ready": True, "per_subject": means.tolist(), "mean": grand,
        "versus_m37": versus, "versus_m38": sign_flip(means - np.asarray(M38_MEAN, float)),
        "source_lda_mean": src_mean,
    }
    out["crown"] = bool(grand > LINE and versus["p"] < CROWN_P)
    out["beats_m38"] = bool(grand > M38_LINE)
    out["source_lda_above_ref"] = bool(src_mean > SOURCE_LDA_REF)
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
