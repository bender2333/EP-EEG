"""M23A: smoothed outlet targets, or a fixed weight on each subwindow.

Does not load a BCI IV-2a E session. Does not modify eval/.
"""
from __future__ import annotations
import argparse, copy, os, time, warnings
from dataclasses import replace

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("MNE_DATA", "/agent/repos/EP-EEG/mne_data")

import numpy as np

from . import m20d as D
from . import m21e as E
from . import m22e as F
from .m36e import RHO_CAP, _jsonable, _outlet_lda, free_row_mass, sign_flip
from .m37e import DECAY, pack as pack_phasic
from .m38e import ARM_SPLIT, M37_MEAN, N_SRC, prepare

U = 1500
EPS = 0.10
ARM_S = "m23a_label_smooth_u1500"
ARM_W = "m23a_window_weight_u1500"
ARMS = (ARM_S, ARM_W)
OUT = D.ROOT / "receipts" / "M23A"
M38_MEAN = np.array([
    0.7708333333333334, 0.5243055555555555, 0.8611111111111112, 0.5868055555555557,
    0.7013888888888888, 0.4861111111111111, 0.8819444444444443, 0.798611111111111,
    0.8159722222222222,
], float)
M37_MEAN = np.asarray(M37_MEAN, float)


def window_weights():
    t = np.arange(11, dtype=float)
    raw = 0.5 + 0.5 * np.sin(np.pi * (t + 0.5) / 11.0)
    return raw / raw.mean()


WINDOW_W = window_weights()


def smooth_targets(lr, labels):
    target = lr.targets(labels)
    idx = lr.output_index
    target[:, idx] = (1.0 - EPS) * target[:, idx] + EPS / 4.0
    return target


def smooth_step(lr, drive, labels):
    """The qualified centered step, with the outlet target smoothed."""
    from cadence.learning import LearningPhaseError, _restrict
    if not lr.config.qualified or lr.config.surprise or not lr.config.centered:
        raise RuntimeError("smoothed step requires qualified centered updates")
    if lr.config.nudge != "cross_entropy" or float(lr.config.temperature) != D.TEMP:
        raise RuntimeError("smoothed step left the frontier nudge")
    labels = lr._labels(labels)
    target = smooth_targets(lr, labels)
    drive = np.asarray(drive, dtype=float)
    if drive.ndim == 1:
        drive = drive[None, :]
    cfg = lr.config
    phases = {"free": lr._qualified_phase(drive, None, cfg.free_steps)}
    if not np.all(phases["free"].qualified):
        raise LearningPhaseError("free", phases)
    free = replace(phases["free"].state, steps=phases["free"].steps)
    taught = lr._taught(free, labels)
    if taught is not None and not taught.any():
        return lr._agreed(free, phases, taught)
    drive, target, _weight = lr._lesson(taught, drive, target, None)
    free = _restrict(free, taught)
    for name, sign in (("nudged", 1.0), ("opposite", -1.0)):
        phases[name] = lr._qualified_phase(
            drive, free, cfg.nudged_steps, lr.nudge_for(target, sign * cfg.beta, None),
        )
        if not np.all(phases[name].qualified):
            raise LearningPhaseError(name, phases, lr._nudged_budget_hint())
    nudged = replace(phases["nudged"].state, steps=phases["nudged"].steps)
    opposite = replace(phases["opposite"].state, steps=phases["opposite"].steps)
    report = lr.update(free, nudged, opposite)
    report["smoothed"] = 1.0
    return report


def aggregate_weighted(sub_scores, sub_ok, fallback, w):
    mask = sub_ok.astype(float) * np.asarray(w, float)
    denom = mask.sum(1)
    mean = (sub_scores * mask[..., None]).sum(1) / np.maximum(denom[:, None], 1.0)
    pred = mean.argmax(1)
    rej = sub_ok.sum(1) == 0
    pred = pred.copy()
    pred[rej] = fallback
    return pred, rej, mean


def _weighted_score(g, packed, split):
    from eval.scoring import fallback_class, score
    y = packed["y" + split]
    sc, _, A, ok = E.evaluate_ordered(g, packed[split], y, packed["ytrain"])
    pred, _rej, mean = aggregate_weighted(
        A[:, :, g["out"]], ok, fallback_class(packed["ytrain"]), WINDOW_W)
    out = score(y, pred, ok)
    out.update(D._margin_stats(mean))
    out["pred"] = pred.tolist()
    out["acc_unweighted"] = sc["acc"]
    out["kappa_unweighted"] = sc["kappa"]
    return out


def _train(g, packed, subject, seed, U, log, mode):
    from cadence.learning import LearningPhaseError
    X, y = D._flat(packed, "train")
    if len(X) % 11 != 0:
        raise RuntimeError("training rows are not 11 subwindows")
    rng = np.random.default_rng(24000 + 100 * int(subject) + int(seed))
    nb = max(1, len(X) // D.BATCH)
    refused = projections = refreshes = refresh_failures = 0
    slow, marks = [], []
    t0 = time.time()
    cache = np.zeros((len(X), len(g["big"].ravel())))
    perm = None
    for u in range(U):
        if u % nb == 0:
            fresh = F.refresh_cache(g, X)
            refreshes += 1
            if fresh is None:
                refresh_failures += 1
            else:
                cache = fresh
            perm = rng.permutation(len(X))
        sl = perm[(u % nb) * D.BATCH:(u % nb + 1) * D.BATCH]
        ts = time.time()
        try:
            h = E._cache_previous(cache, sl)
            drive = E.carry_drive(g, X, sl, h)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if mode == "smooth":
                    smooth_step(g["lr"], drive, y[sl])
                else:
                    g["lr"].step(drive, y[sl], weight=WINDOW_W[np.asarray(sl) % 11])
            if D.project(g, free_cap=RHO_CAP):
                projections += 1
        except LearningPhaseError:
            refused += 1
        slow.append(time.time() - ts)
        if u + 1 == 20 and (float(np.median(slow)) > 8.0 or refused > 10):
            log(f"crash-stop u=20 refused={refused}")
            break
        if (u + 1) in (500, 1000) and len(slow) == u + 1:
            if mode == "weight":
                te = _weighted_score(g, packed, "val")
            else:
                te, _, _, _ = E.evaluate_ordered(g, packed["val"], packed["yval"], packed["ytrain"])
            marks.append({"u": u + 1, "acc": te["acc"], "kappa": te["kappa"], "settle_rate": te["settle_rate"]})
            log(f"checkpoint u={u + 1} acc={te['acc']}")
        if (u + 1) % 100 == 0 or u + 1 == U:
            log(f"u={u + 1} refused={refused} t={time.time() - t0:.0f}")
    return {
        "crashed": len(slow) < U, "refused": refused, "updates": len(slow),
        "projections": projections, "refreshes": refreshes, "refresh_failures": refresh_failures,
        "wall_s": time.time() - t0, "median_step_s": float(np.median(slow)) if slow else None,
        "checkpoints": marks, "certified_end": bool(E.certificate_now(g).get("certified")),
        "mode": mode,
    }


_PACK = {}


def _packed(subject):
    if subject not in _PACK:
        _PACK[subject] = pack_phasic(D.load_t(subject), "m37e_m36e_wta_phasic_tonic_decay")
    return copy.deepcopy(_PACK[subject])


def _ordered_decision(g, packed, weighted):
    from eval.scoring import fallback_class, score
    y = packed["yval"]
    sc, _, A, ok = E.evaluate_ordered(g, packed["val"], y, packed["ytrain"])
    if not weighted:
        return sc, A, ok
    pred, _rej, mean = aggregate_weighted(
        A[:, :, g["out"]], ok, fallback_class(packed["ytrain"]), WINDOW_W)
    out = score(y, pred, ok)
    out.update(D._margin_stats(mean))
    out["pred"] = pred.tolist()
    out["acc_unweighted"] = sc["acc"]
    out["kappa_unweighted"] = sc["kappa"]
    return out, A, ok


def _finish_score(g, packed, mode):
    weighted = mode == "weight"
    te, A, ok = _ordered_decision(g, packed, weighted)
    saved = g["alpha"]
    g["alpha"] = 0.0
    try:
        te0, A0, ok0 = _ordered_decision(g, packed, weighted)
    finally:
        g["alpha"] = saved
    te["lag1_big"] = E.lag1_big(A, ok, g["big"].ravel())
    te["lag1_big_alpha0"] = E.lag1_big(A0, ok0, g["big"].ravel())
    if te["lag1_big"] is not None and te["lag1_big_alpha0"] is not None:
        te["lag1_gap"] = float(te["lag1_big"] - te["lag1_big_alpha0"])
    else:
        te["lag1_gap"] = None
    te["acc_alpha0"] = te0["acc"]
    return te


def run_job(subject, arm, seed, U=U):
    from ep_eeg.m13_common import env_info, write_receipt
    t0 = time.time()
    seal = D.seal_or_stop()
    log = lambda m, a=arm, s=subject, seed=seed: print(f"[{a} A{s:02d} s{seed}] {m}", flush=True)
    mode = "smooth" if arm == ARM_S else "weight"
    g = prepare(subject, seed, ARM_SPLIT)
    cfg = g["lr"].config
    if (float(cfg.decay) != DECAY or g["ns"] != N_SRC or cfg.centered is not True
            or cfg.nudge != "cross_entropy" or float(cfg.temperature) != D.TEMP):
        raise RuntimeError("graph does not match the preregistration")
    packed = _packed(subject)
    xtr, _ = D._flat(packed, "train")
    if xtr.shape[1] != N_SRC:
        raise RuntimeError(f"drive width {xtr.shape[1]}")
    sense = D.condition_sensory(g, xtr)
    cert0 = E.certificate_now(g)
    sym0 = E.symmetry_gap(g)
    rho0 = free_row_mass(g)
    if not cert0.get("certified") or sym0 != 0.0 or rho0 > RHO_CAP + 1e-8:
        raise RuntimeError(f"init checks failed rho={rho0} sym={sym0}")
    tr = _train(g, packed, subject, seed, U, log, mode)
    wpath = OUT / "weights" / f"{arm}_A{subject:02d}_s{seed}_U{U}.npz"
    wpath.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        wpath, eff=np.asarray(g["lr"].brain.efficacy, float),
        bias=np.asarray(g["lr"].brain.bias, float),
        csp_filters=np.asarray(packed["filters"], float),
    )
    rec = {
        "stage": "M23A", "kind": "confirm", "arm": arm, "subject": int(subject), "seed": int(seed),
        "U": int(U), "alpha": float(g["alpha"]), "n_sources": int(g["ns"]),
        "decay": float(g["lr"].config.decay), "centered": True,
        "nudge": g["lr"].config.nudge, "temperature": float(g["lr"].config.temperature),
        "epsilon": EPS if mode == "smooth" else 0.0,
        "window_weights": WINDOW_W.tolist() if mode == "weight" else None,
        "standardize": _jsonable(packed["standardize"]),
        "cert_init": cert0, "symmetry_init": sym0, "row_mass_init": rho0,
        "sense_condition": sense, "train": tr, "crashed": bool(tr["crashed"]),
        "certified_end": bool(tr["certified_end"]), "symmetry_gap": E.symmetry_gap(g),
        "weights": str(wpath.relative_to(D.ROOT)), "e_seal": seal,
    }
    if not tr["crashed"]:
        te = _finish_score(g, packed, mode)
        probes = _outlet_lda(g, packed)
        pred = te.pop("pred")
        rec["train"]["checkpoints"] = list(tr["checkpoints"]) + [{
            "u": int(U), "acc": te["acc"], "kappa": te["kappa"], "settle_rate": te["settle_rate"],
            "rejected_trials": te.get("rejected_trials"),
        }]
        rec.update({"test": te, "pred": pred, "y": np.asarray(packed["yval"]).tolist(), "probes": _jsonable(probes)})
    rec["env"] = env_info()
    rec["wall_s"] = time.time() - t0
    path = OUT / "confirm" / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"
    write_receipt(path, rec)
    _ledger(rec)
    acc = None if "test" not in rec else rec["test"]["acc"]
    log(f"DONE acc={acc}")
    return rec


def _ledger(rec):
    path = D.ROOT / "results.tsv"
    test = rec.get("test") or {}
    ok = (not rec.get("crashed") and rec.get("certified_end") and rec.get("symmetry_gap") == 0.0
          and float(rec.get("row_mass_init", 9.0)) <= RHO_CAP + 1e-8
          and (rec.get("test") or {}).get("settle_rate", 0) >= 0.98
          and rec["train"].get("refused", 0) / max(int(rec["train"].get("updates", 1)), 1) <= 0.02)
    status = "confirm" if ok else "crash"
    row = (f"{rec.get('env', {}).get('commit', 'unknown')}\tM23A\t{rec['arm']}\t"
           f"{test.get('kappa', float('nan')):.6f}\t{test.get('acc', float('nan')):.6f}\t"
           f"{test.get('settle_rate', float('nan')):.4f}\t{rec['seed']}\t{rec.get('wall_s', float('nan')):.1f}\t"
           f"{status}\tA{rec['subject']:02d} U={rec['U']}\n")
    with path.open("a") as f:
        f.write(row)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=ARMS, required=True)
    ap.add_argument("--subjects", nargs="+", type=int, default=list(range(1, 10)))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    a = ap.parse_args(argv)
    D.seal_or_stop()
    for subject in a.subjects:
        for seed in a.seeds:
            path = OUT / "confirm" / f"{a.arm}_A{subject:02d}_s{seed}_U{U}.json"
            if path.is_file():
                print("exists", path.name, flush=True)
                continue
            run_job(subject, a.arm, seed)


if __name__ == "__main__":
    main()
