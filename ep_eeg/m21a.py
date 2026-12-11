"""M21A: centered +/- beta is the existing step; arm 2 anneals eta and beta.

Does not load a BCI IV-2a E session.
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
from .m38e import ARM_SPLIT, N_SRC, prepare

U = 1500
ETA0 = 0.3
BETA0 = 0.04
ARM_EP = "m21a_centered_ep_u1500"
ARM_COS = "m21a_centered_ep_cosine_u1500"
ARMS = (ARM_EP, ARM_COS)
OUT = D.ROOT / "receipts" / "M21A"
M38_MEAN = np.array([
    0.7708333333333334, 0.5243055555555555, 0.8611111111111112, 0.5868055555555557,
    0.7013888888888888, 0.4861111111111111, 0.8819444444444443, 0.798611111111111,
    0.8159722222222222,
], float)
SOURCE_LDA = 0.7222222222222222
SMALL_LDA = 0.7210648148148148


def eta_of(u, U=U):
    return 0.5 * ETA0 * (1.0 + np.cos(np.pi * u / U))


def beta_of(u, U=U):
    if u < U // 2:
        return BETA0
    span = U // 2
    return BETA0 * (0.25 + 0.75 * 0.5 * (1.0 + np.cos(np.pi * (u - U // 2) / span)))


def _train(g, packed, subject, seed, U, log, schedule):
    from cadence.learning import LearningPhaseError
    if g["lr"].config.centered is not True:
        raise RuntimeError("centered EP is not the configured update")
    X, y = D._flat(packed, "train")
    rng = np.random.default_rng(24000 + 100 * int(subject) + int(seed))
    nb = max(1, len(X) // D.BATCH)
    refused = projections = refreshes = refresh_failures = 0
    slow, marks = [], []
    opposite_seen = False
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
        if schedule:
            g["lr"].config = replace(g["lr"].config, eta=float(eta_of(u, U)), beta=float(beta_of(u, U)))
        ts = time.time()
        try:
            h = E._cache_previous(cache, sl)
            drive = E.carry_drive(g, X, sl, h)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                state, _rep = g["lr"].step(drive, y[sl])
            if state.opposite is not None:
                opposite_seen = True
            if D.project(g, free_cap=RHO_CAP):
                projections += 1
        except LearningPhaseError:
            refused += 1
        slow.append(time.time() - ts)
        if u + 1 == 20 and (float(np.median(slow)) > 8.0 or refused > 10):
            log(f"crash-stop u=20 refused={refused}")
            break
        if (u + 1) in (500, 1000) and len(slow) == u + 1:
            te, _, _, _ = E.evaluate_ordered(g, packed["val"], packed["yval"], packed["ytrain"])
            marks.append({"u": u + 1, "acc": te["acc"], "kappa": te["kappa"], "settle_rate": te["settle_rate"]})
            log(f"checkpoint u={u + 1} acc={te['acc']}")
        if (u + 1) % 100 == 0 or u + 1 == U:
            log(f"u={u + 1} refused={refused} t={time.time() - t0:.0f}")
    if not opposite_seen and len(slow) > refused:
        raise RuntimeError("no step returned a negative-beta phase")
    return {
        "crashed": len(slow) < U, "refused": refused, "updates": len(slow),
        "projections": projections, "refreshes": refreshes, "refresh_failures": refresh_failures,
        "wall_s": time.time() - t0, "median_step_s": float(np.median(slow)) if slow else None,
        "checkpoints": marks, "certified_end": bool(E.certificate_now(g).get("certified")),
        "opposite_seen": opposite_seen, "centered": True,
    }


_PACK = {}


def _packed(subject):
    if subject not in _PACK:
        _PACK[subject] = pack_phasic(D.load_t(subject), "m37e_m36e_wta_phasic_tonic_decay")
    return copy.deepcopy(_PACK[subject])


def run_job(subject, arm, seed, U=U):
    from ep_eeg.m13_common import env_info, write_receipt
    t0 = time.time()
    seal = D.seal_or_stop()
    log = lambda m, a=arm, s=subject, seed=seed: print(f"[{a} A{s:02d} s{seed}] {m}", flush=True)
    g = prepare(subject, seed, ARM_SPLIT)
    if float(g["lr"].config.decay) != DECAY or g["ns"] != N_SRC or g["lr"].config.centered is not True:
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
    tr = _train(g, packed, subject, seed, U, log, schedule=(arm == ARM_COS))
    wpath = OUT / "weights" / f"{arm}_A{subject:02d}_s{seed}_U{U}.npz"
    wpath.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        wpath, eff=np.asarray(g["lr"].brain.efficacy, float),
        bias=np.asarray(g["lr"].brain.bias, float),
        csp_filters=np.asarray(packed["filters"], float),
    )
    rec = {
        "stage": "M21A", "kind": "confirm", "arm": arm, "subject": int(subject), "seed": int(seed),
        "U": int(U), "alpha": float(g["alpha"]), "n_sources": int(g["ns"]),
        "decay": float(g["lr"].config.decay), "centered": True,
        "standardize": _jsonable(packed["standardize"]),
        "cert_init": cert0, "symmetry_init": sym0, "row_mass_init": rho0,
        "sense_condition": sense, "train": tr, "crashed": bool(tr["crashed"]),
        "certified_end": bool(tr["certified_end"]), "symmetry_gap": E.symmetry_gap(g),
        "weights": str(wpath.relative_to(D.ROOT)), "e_seal": seal,
        "schedule": arm == ARM_COS,
    }
    if not tr["crashed"]:
        te, _ = F.evaluate(g, packed["val"], packed["yval"], packed["ytrain"])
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
    row = (f"{rec.get('env', {}).get('commit', 'unknown')}\tM21A\t{rec['arm']}\t"
           f"{test.get('kappa', float('nan')):.6f}\t{test.get('acc', float('nan')):.6f}\t"
           f"{test.get('settle_rate', float('nan')):.4f}\t{rec['seed']}\t{rec.get('wall_s', float('nan')):.1f}\t"
           f"{status}\tA{rec['subject']:02d} U={rec['U']}\n")
    with path.open("a") as f:
        f.write(row)


def _accs(arm, seed):
    import json
    out = []
    for subject in range(1, 10):
        path = OUT / "confirm" / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"
        if not path.is_file():
            return None
        rec = json.loads(path.read_text())
        if rec.get("crashed") or not rec.get("certified_end") or rec.get("symmetry_gap") != 0.0:
            return None
        marks = [c for c in rec["train"]["checkpoints"] if int(c["u"]) == U]
        if not marks:
            return None
        out.append(float(marks[-1]["acc"]))
    return out


def summarize():
    rows = []
    for seed in (0, 1, 2):
        got = _accs(ARM_COS, seed)
        if got is None:
            return None
        rows.append(got)
    means = np.mean(np.asarray(rows, float), axis=0)
    return {"mean": float(means.mean()), "vs_m38": sign_flip(means - M38_MEAN), "per_subject": means.tolist()}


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
