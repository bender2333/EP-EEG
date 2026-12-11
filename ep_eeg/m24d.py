"""M24D: pin the learnable front's scale, then add a fresh big-lake carry.

T session only. Arm 1 is the M23 front with one positive rescaling of W after
every accepted update. Arm 2 adds the M22E epoch-fresh causal envelope,
alpha = exp(-1/2), and still decides from a trajectory that starts at zero.
"""
from __future__ import annotations
import argparse, json, time, warnings
from pathlib import Path

import numpy as np

from cadence.learning import LearningPhaseError

from . import m14 as M
from . import m20d as D
from .m16_spatial import broadband_csp
from .m18_synth import subspace_energy
from .m23d import (
    CSP_K, _flat_raw, _phases, build_front, front_direction, powers, rms_mom_step, windows_of,
)

ROOT = D.ROOT
OUT = ROOT / "receipts" / "M24D"
ARMS = ("spatial_hier_learnable_front_normlocked", "bsl_carry_learnable_front_normlocked")
SCREEN = D.SCREEN
SPATIAL_HIER_SCREEN = 0.5034722222222222
ACC_PROMOTE = SPATIAL_HIER_SCREEN + 0.03
ALPHA = float(np.exp(-0.5))
SLOPE_CHECK = 0.05
CRASH_S = 8.0


def promotes(mean_acc, certified=True, crashed=False):
    return bool(mean_acc >= ACC_PROMOTE - 1e-12 and certified and not crashed)


def sensory_drive_rms(g, p):
    """Median over small-lake neurons of the RMS of the linear sensory drive."""
    eff = np.asarray(g["lr"].brain.efficacy, float)
    sense = g["path"] == D.PATHS["sense"]
    vals = []
    for neuron in g["small"].ravel():
        m = sense & (g["post"] == int(neuron))
        drive = p[:, g["pre"][m]] @ eff[m]
        vals.append(float(np.sqrt(np.mean(drive ** 2))))
    return float(np.median(vals))


def lock_W(g, x, target):
    """Positive scale of W so this training batch matches the initial drive RMS."""
    base = np.array(g["W"], float)

    def rms_at(scale):
        return sensory_drive_rms(g, powers(scale * base, x)[0])

    lo, hi = 1e-3, 1.0
    for _ in range(16):
        if rms_at(hi) >= target:
            break
        hi *= 2.0
    best_s, best_err = 1.0, abs(rms_at(1.0) - target)
    for _ in range(24):
        mid = float(np.sqrt(lo * hi))
        val = rms_at(mid)
        err = abs(val - target)
        if err < best_err:
            best_s, best_err = mid, err
        if val > target:
            hi = mid
        else:
            lo = mid
    g["W"] = best_s * base
    got = sensory_drive_rms(g, powers(g["W"], x)[0])
    return {"scale": float(best_s), "rms": float(got)}


def cache_previous(cache, indices):
    """Sub-window 0 of a trial reads zeros. Later sub-windows read the cached predecessor."""
    h = np.zeros((len(indices), cache.shape[1]))
    nsub = M.N_SUB
    for k, i in enumerate(np.asarray(indices, int)):
        if int(i) % nsub == 0:
            continue
        h[k] = cache[int(i) - 1]
    return h


def _drive(g, p, h=None):
    drive = D.drive_of(g, p)
    if h is not None and g.get("alpha"):
        drive[:, g["big"].ravel()] += float(g["alpha"]) * h
    return drive


def refresh_cache(g, X):
    """Causal free pass at the current W. Does not change a synapse."""
    nsub = M.N_SUB
    if len(X) % nsub != 0:
        raise RuntimeError("training rows are not a whole number of trials")
    n = len(X) // nsub
    trials = np.asarray(X, float).reshape(n, nsub, M.P, M.NL)
    big = g["big"].ravel()
    cache = np.zeros((len(X), len(big)))
    alpha = float(g.get("alpha") or 0.0)
    for start in range(0, n, 16):
        sl = trials[start:start + 16]
        B = len(sl)
        h = np.zeros((B, len(big)))
        for t in range(nsub):
            p = powers(g["W"], sl[:, t])[0]
            drive = _drive(g, p, h if alpha else None)
            eq = g["lr"].brain.equilibrate(drive, budget=D.FREE_STEPS, tolerance=D.TOL, damping=3)
            act = np.asarray(eq.state.activation)
            if not np.all(np.asarray(eq.converged) & np.all(np.isfinite(act), 1)):
                return None
            rows = np.arange(start, start + B) * nsub + t
            cache[rows] = act[:, big]
            h = act[:, big]
    return cache


def one_update(g, x, y, h=None):
    p, jac = powers(g["W"], x)
    drive = _drive(g, p, h)
    free, nudged, opposite = _phases(g, drive, y)
    edges, neurons = g["lr"].contrast(free.state, nudged.state, opposite.state)
    w_before = np.array(g["lr"].brain.efficacy, float)
    g["lr"].apply(float(g["lr"].config.eta) * np.asarray(edges, float),
                  float(g["lr"].config.eta_bias) * np.asarray(neurons, float))
    eff_now = np.array(g["lr"].brain.efficacy, float)
    bias_now = np.array(g["lr"].brain.bias, float)
    g["lr"].brain = g["lr"].brain.with_parameters(efficacy=w_before, bias=bias_now)
    delta = front_direction(g, jac, free, nudged, opposite)
    g["lr"].brain = g["lr"].brain.with_parameters(efficacy=eff_now, bias=bias_now)
    g["W"], g["velocity"] = rms_mom_step(delta, g["W"], g["velocity"])
    return lock_W(g, x, g["rms_target"])


def train(g, X, y, subject, U, log=print):
    rng = np.random.default_rng(24000 + 100 * int(subject) + int(g["seed"]))
    nb = max(1, len(X) // D.BATCH)
    refused = projected = refreshes = refresh_failures = 0
    scales = []
    slow = []
    t0 = time.time()
    take = np.random.default_rng(17017 + int(subject)).choice(len(X), size=min(32, len(X)), replace=False)
    diag0 = D.diagnose(g, powers(g["W"], X[take])[0], y[take])
    cache = np.zeros((len(X), len(g["big"].ravel())))
    carry = bool(g.get("alpha"))
    for u in range(U):
        if u % nb == 0:
            perm = rng.permutation(len(X))
            if carry:
                fresh = refresh_cache(g, X)
                refreshes += 1
                if fresh is None:
                    refresh_failures += 1
                else:
                    cache = fresh
        sl = perm[(u % nb) * D.BATCH:(u % nb + 1) * D.BATCH]
        ts = time.time()
        try:
            h = cache_previous(cache, sl) if carry else None
            info = one_update(g, X[sl], y[sl], h)
            scales.append(info["scale"])
        except LearningPhaseError:
            refused += 1
        if D.project(g):
            projected += 1
        slow.append(time.time() - ts)
        if u + 1 == 20:
            med = float(np.median(slow))
            if med > CRASH_S or refused > 10:
                log(f"crash-stop u=20 median_step={med:.3f}s refused={refused}")
                break
        if (u + 1) % 250 == 0 or u + 1 == U:
            log(f"u={u + 1} refused={refused} med_step={float(np.median(slow)):.3f}s "
                f"Wrel={np.linalg.norm(g['W'] - g['W0']) / np.linalg.norm(g['W0']):.3f} t={time.time() - t0:.0f}")
    diag1 = D.diagnose(g, powers(g["W"], X[take])[0], y[take]) if slow else None
    slope = None if not diag1 else diag1["layers"]["small"]["abs_slope"]
    return {
        "updates": 0 if not slow else int(len(slow)), "refused": refused, "projections": projected,
        "refreshes": refreshes, "refresh_failures": refresh_failures,
        "wall_s": time.time() - t0, "median_step_s": float(np.median(slow)) if slow else None,
        "crashed": bool(not slow or len(slow) < U),
        "diag_init": diag0, "diag_final": diag1, "small_slope": slope,
        "slope_above_0.05": bool(slope is not None and slope > SLOPE_CHECK),
        "lock_scale_median": float(np.median(scales)) if scales else None,
        "certified_end": bool(D.certificate(g).get("certified")), "free_mass_end": D.free_mass(g),
    }


def evaluate_independent(g, trials, y, ytr):
    p = powers(g["W"], trials.reshape(-1, M.P, M.NL))[0]
    src = p.reshape(len(y), M.N_SUB, M.NL)
    return D.evaluate_split(g, src, y, ytr)


def evaluate_causal(g, trials, y, ytr):
    """Zero-initial causal rollout. trials is (n, 11, 32, 22)."""
    n = len(y)
    big = g["big"].ravel()
    A = np.zeros((n * M.N_SUB, g["n"]))
    OK = np.zeros(n * M.N_SUB, bool)
    alpha = float(g.get("alpha") or 0.0)
    for start in range(0, n, 16):
        sl = trials[start:start + 16]
        B = len(sl)
        h = np.zeros((B, len(big)))
        for t in range(M.N_SUB):
            p = powers(g["W"], sl[:, t])[0]
            drive = _drive(g, p, h if alpha else None)
            eq = g["lr"].brain.equilibrate(drive, budget=D.EVAL_STEPS, tolerance=D.EVAL_TOL, damping=3)
            act = np.asarray(eq.state.activation)
            rows = np.arange(start, start + B) * M.N_SUB + t
            A[rows] = act
            OK[rows] = np.asarray(eq.converged) & np.all(np.isfinite(act), 1)
            h = act[:, big]
    src = A[:, :g["ns"]].reshape(n, M.N_SUB, g["ns"])
    # score with the same frozen aggregation, using the causal activations
    from eval.scoring import aggregate, fallback_class, score
    from sklearn.metrics import confusion_matrix
    ok = OK.reshape(n, M.N_SUB)
    out_act = A[:, g["out"]].reshape(n, M.N_SUB, D.N_OUT)
    pred, _rej = aggregate(out_act, ok, fallback_class(ytr))
    sc = score(y, pred, ok)
    sc.update(D._margin_stats(D.trial_mean(out_act, ok)))
    sc["confusion"] = confusion_matrix(y, pred, labels=[0, 1, 2, 3]).tolist()
    sc["pred"] = pred.tolist()
    feats = {
        "source": D.trial_mean(src, ok),
        "small": D.trial_mean(A[:, g["small"].ravel()].reshape(n, M.N_SUB, g["small"].size), ok),
        "big": D.trial_mean(A[:, g["big"].ravel()].reshape(n, M.N_SUB, g["big"].size), ok),
    }
    feats["small_big"] = np.concatenate([feats["small"], feats["big"]], 1)
    return sc, feats


def _csp(seg, y, W):
    filters = broadband_csp(np.asarray(seg), np.asarray(y))
    U = np.asarray(filters[:CSP_K], float).T
    return subspace_energy(W, U)


def _existing(arm, subject, seed, U):
    for folder in ("screen", "confirm"):
        p = OUT / folder / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"
        if p.is_file():
            return p
    return None


def run_job(subject, arm, seed, U, log=print):
    import hashlib
    t0 = time.time()
    seal = D.seal_or_stop()
    data = D.load_t(subject)
    g = build_front(21000 + 100 * int(subject) + int(seed), eta=D.ETA)
    g["arm"] = arm
    g["seed"] = int(seed)
    g["alpha"] = ALPHA if arm == "bsl_carry_learnable_front_normlocked" else 0.0
    trials = {"train": windows_of(data["train"]["seg"]), "val": windows_of(data["val"]["seg"])}
    y = {"train": np.asarray(data["train"]["y"], int), "val": np.asarray(data["val"]["y"], int)}
    X, _ = _flat_raw({"train": trials["train"], "ytrain": y["train"]}, "train")
    p0 = powers(g["W"], X)[0]
    sense = D.condition_sensory(g, p0, cap=D.SENSE_CAP)
    g["rms_target"] = float(sense["v_rms_median"])
    cert0 = D.certificate(g)
    if not cert0.get("certified"):
        raise RuntimeError(f"init certificate failed: {cert0}")
    csp0 = _csp(data["train"]["seg"], y["train"], g["W0"])
    tr = train(g, X, np.repeat(y["train"], M.N_SUB), subject, U, log=log)
    if g["alpha"]:
        te, te_feats = evaluate_causal(g, trials["val"], y["val"], y["train"])
        tr_sc, tr_feats = evaluate_causal(g, trials["train"], y["train"], y["train"])
    else:
        te, te_feats, _ = evaluate_independent(g, trials["val"], y["val"], y["train"])
        tr_sc, tr_feats, _ = evaluate_independent(g, trials["train"], y["train"], y["train"])
    pred = te.pop("pred")
    tr_sc.pop("pred", None)
    probed = D.probes(tr_feats, y["train"], te_feats, y["val"])
    wpath = OUT / "weights" / f"{arm}_A{subject:02d}_s{seed}_U{U}.npz"
    wpath.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(wpath, eff=np.asarray(g["lr"].brain.efficacy, float),
                        bias=np.asarray(g["lr"].brain.bias, float), W=g["W"], W0=g["W0"])
    from ep_eeg.m13_common import env_info, write_receipt
    rec = {
        "stage": "M24D", "split": "val", "subject": int(subject), "arm": arm, "seed": int(seed),
        "U": int(U), "eta": D.ETA, "alpha": float(g["alpha"]), "rms_target": g["rms_target"],
        "cert_init": cert0, "sense_condition": sense, "train": tr, "test": te, "train_score": tr_sc,
        "probes": probed, "pred": pred, "y": y["val"].tolist(),
        "gap_big_minus_argmax": float(probed["big"]["acc_val"] - te["acc"]),
        "csp_energy_init": csp0, "csp_energy": _csp(data["train"]["seg"], y["train"], g["W"]),
        "front_rel": float(np.linalg.norm(g["W"] - g["W0"]) / (np.linalg.norm(g["W0"]) + 1e-12)),
        "small_slope": tr.get("small_slope"),
        "data_sha256": hashlib.sha256(np.ascontiguousarray(trials["train"]).tobytes()
                                      + np.ascontiguousarray(trials["val"]).tobytes()).hexdigest(),
        "e_seal": seal, "env": env_info(), "weights": str(wpath.relative_to(ROOT)),
        "wall_s": time.time() - t0, "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    folder = "screen" if int(subject) in SCREEN and int(seed) == 0 else "confirm"
    write_receipt(OUT / folder / f"{arm}_A{subject:02d}_s{seed}_U{U}.json", rec)
    log(f"DONE acc={te['acc']:.4f} k={te['kappa']:.4f} slope={tr.get('small_slope')} "
        f"csp={rec['csp_energy']:.3f} bigLDA={probed['big']['acc_val']:.4f}")
    return rec


def screen_rows(U=500):
    rows = {}
    for arm in ARMS:
        acc, certs, crashes, missing = [], [], [], []
        for s in SCREEN:
            path = _existing(arm, s, 0, U)
            if path is None:
                missing.append(s)
                continue
            rec = json.loads(path.read_text())
            acc.append(rec["test"]["acc"])
            certs.append(bool(rec["train"]["certified_end"]))
            crashes.append(bool(rec["train"]["crashed"]))
        if missing:
            rows[arm] = {"missing": missing}
            continue
        mean = float(np.mean(acc))
        ok = all(certs) and not any(crashes)
        rows[arm] = {"acc": acc, "mean": mean, "certified": ok, "promote": promotes(mean, ok, False)}
    return rows


def _run_missing(arm, subjects, seeds, U):
    for seed in seeds:
        for subject in subjects:
            if _existing(arm, subject, seed, U):
                print("exists", arm, subject, seed, flush=True)
                continue
            run_job(subject, arm, seed, U, log=lambda m, arm=arm, s=subject, seed=seed: print(
                f"[{arm} A{s:02d} s{seed}] {m}", flush=True))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--subject", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--U", type=int, default=500)
    ap.add_argument("--screen", action="store_true")
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    a = ap.parse_args(argv)
    if a.screen:
        for arm in ARMS:
            _run_missing(arm, SCREEN, [0], a.U)
        print(json.dumps(screen_rows(a.U), indent=2), flush=True)
        return
    if a.confirm:
        winners = [arm for arm, row in screen_rows(500).items() if row.get("promote")]
        print("winners", winners, flush=True)
        for arm in winners:
            _run_missing(arm, range(1, 10), a.seeds, 500)
        return
    if a.arm is None or a.subject is None:
        ap.error("--arm and --subject are required unless --screen or --confirm")
    run_job(a.subject, a.arm, a.seed, a.U, log=print)


if __name__ == "__main__":
    main()
