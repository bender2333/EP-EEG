"""M22A: outlet temperature, and a batch of 8 with eta_bias tied to eta.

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
from .m36e import RHO_CAP, _jsonable, _outlet_lda, _train_wta, free_row_mass, sign_flip
from .m37e import DECAY, pack as pack_phasic
from .m38e import ARM_SPLIT, M37_MEAN, N_SRC, prepare

U = 1500
ETA0 = 0.3
T_LOCK = 0.03961674327104443
B_ARM = 8
ARM_T = "m22a_ce_temperature_u1500"
ARM_B = "m22a_batch8_coupled_cosine_u1500"
ARMS = (ARM_T, ARM_B)
OUT = D.ROOT / "receipts" / "M22A"
M38_MEAN = np.array([
    0.7708333333333334, 0.5243055555555555, 0.8611111111111112, 0.5868055555555557,
    0.7013888888888888, 0.4861111111111111, 0.8819444444444443, 0.798611111111111,
    0.8159722222222222,
], float)
M37_MEAN = np.asarray(M37_MEAN, float)


def eta_of(u, U=U):
    return 0.5 * ETA0 * (1.0 + np.cos(np.pi * u / U))


def _train_batch(g, packed, subject, seed, U, log):
    from cadence.learning import LearningPhaseError
    if g["lr"].config.centered is not True or g["lr"].config.nudge != "cross_entropy":
        raise RuntimeError("arm 2 is not the centered cross-entropy update")
    if g["lr"].config.temperature != D.TEMP:
        raise RuntimeError("arm 2 changed the frontier temperature")
    X, y = D._flat(packed, "train")
    rng = np.random.default_rng(24000 + 100 * int(subject) + int(seed))
    nb = max(1, len(X) // B_ARM)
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
        sl = perm[(u % nb) * B_ARM:(u % nb + 1) * B_ARM]
        eta = float(eta_of(u, U))
        g["lr"].config = replace(g["lr"].config, eta=eta, eta_bias=eta / 10.0)
        ts = time.time()
        try:
            h = E._cache_previous(cache, sl)
            drive = E.carry_drive(g, X, sl, h)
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
            te, _, _, _ = E.evaluate_ordered(g, packed["val"], packed["yval"], packed["ytrain"])
            marks.append({"u": u + 1, "acc": te["acc"], "kappa": te["kappa"], "settle_rate": te["settle_rate"]})
            log(f"checkpoint u={u + 1} acc={te['acc']}")
        if (u + 1) % 100 == 0 or u + 1 == U:
            log(f"u={u + 1} refused={refused} t={time.time() - t0:.0f}")
    cfg = g["lr"].config
    return {
        "crashed": len(slow) < U, "refused": refused, "updates": len(slow),
        "projections": projections, "refreshes": refreshes, "refresh_failures": refresh_failures,
        "wall_s": time.time() - t0, "median_step_s": float(np.median(slow)) if slow else None,
        "checkpoints": marks, "certified_end": bool(E.certificate_now(g).get("certified")),
        "batch": B_ARM, "presentations": int(len(slow) * B_ARM),
        "eta_end": float(cfg.eta), "eta_bias_end": float(cfg.eta_bias),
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
    if arm == ARM_T:
        g["lr"].config = replace(g["lr"].config, temperature=T_LOCK)
    cfg = g["lr"].config
    if (float(cfg.decay) != DECAY or g["ns"] != N_SRC or cfg.centered is not True
            or cfg.nudge != "cross_entropy"):
        raise RuntimeError("graph does not match the preregistration")
    if arm == ARM_T and cfg.temperature != T_LOCK:
        raise RuntimeError("temperature was not locked")
    if arm == ARM_B and cfg.temperature != D.TEMP:
        raise RuntimeError("arm 2 temperature drifted")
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
    tr = _train_wta(g, packed, subject, seed, U, log) if arm == ARM_T else _train_batch(
        g, packed, subject, seed, U, log)
    wpath = OUT / "weights" / f"{arm}_A{subject:02d}_s{seed}_U{U}.npz"
    wpath.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        wpath, eff=np.asarray(g["lr"].brain.efficacy, float),
        bias=np.asarray(g["lr"].brain.bias, float),
        csp_filters=np.asarray(packed["filters"], float),
    )
    rec = {
        "stage": "M22A", "kind": "confirm", "arm": arm, "subject": int(subject), "seed": int(seed),
        "U": int(U), "alpha": float(g["alpha"]), "n_sources": int(g["ns"]),
        "decay": float(g["lr"].config.decay), "centered": True,
        "nudge": g["lr"].config.nudge, "temperature": float(g["lr"].config.temperature),
        "standardize": _jsonable(packed["standardize"]),
        "cert_init": cert0, "symmetry_init": sym0, "row_mass_init": rho0,
        "sense_condition": sense, "train": tr, "crashed": bool(tr["crashed"]),
        "certified_end": bool(tr["certified_end"]), "symmetry_gap": E.symmetry_gap(g),
        "weights": str(wpath.relative_to(D.ROOT)), "e_seal": seal,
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
    row = (f"{rec.get('env', {}).get('commit', 'unknown')}\tM22A\t{rec['arm']}\t"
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


def summarize(arm):
    rows = []
    for seed in (0, 1, 2):
        got = _accs(arm, seed)
        if got is None:
            return None
        rows.append(got)
    means = np.mean(np.asarray(rows, float), axis=0)
    return {
        "mean": float(means.mean()),
        "vs_m38": sign_flip(means - M38_MEAN),
        "vs_m37": sign_flip(means - M37_MEAN),
        "per_subject": means.tolist(),
    }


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
