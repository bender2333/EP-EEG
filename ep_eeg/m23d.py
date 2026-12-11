"""M23D: finish the uncapped wide-band run, and a learnable spatial front on spatial_hier.

T session only. The wide arm is M22's graph with the step-time stop raised from 2s to 8s.
The front arm keeps M20D spatial_hier and replaces the fixed average reference by a
22 by 22 matrix, updated from the same equilibrium-propagation contrast by the M18
rms_mom rule.
"""
from __future__ import annotations
import argparse, json, time, warnings
from pathlib import Path

import numpy as np

from cadence.learning import LearningPhaseError

from . import m14 as M
from . import m20d as D
from . import m22d as Wide
from .m16_spatial import broadband_csp
from .m18_fix import MOMENTUM, TARGET_REL, pathway_scale
from .m18_synth import subspace_energy

ROOT = D.ROOT
OUT = ROOT / "receipts" / "M23D"
ARMS = ("band_hier_wide_uncapped_u500", "spatial_hier_learnable_front_rmsmom")
SCREEN = D.SCREEN
SPATIAL_HIER_SCREEN = 0.5034722222222222
C_SCREEN = 0.45486111111111116
ACC_PROMOTE = SPATIAL_HIER_SCREEN + 0.03
# A01 small-lake LDA of the 20-step uncapped run. A question, not a second promotion line.
A01_SMALL_LDA_AT_20 = 0.5729166666666666
CRASH_S = 8.0
CSP_K = 4


def promotes(mean_acc):
    return bool(mean_acc >= ACC_PROMOTE - 1e-12)


def car_matrix():
    """Same open-loop map as spatial_hier: gain 2 times the average reference."""
    eye = np.eye(M.NL)
    return M.G_FRONT * (eye - np.ones((M.NL, M.NL)) / M.NL)


def powers(W, x):
    """Square-mean power of W x. x is (batch, time, lead). Returns p (batch, lead) and dp/dW per sample."""
    v = np.einsum("cj,btj->btc", W, x)
    t = np.tanh(0.5 * v)
    phi = M.SQ_ODD * t + t * t
    dphi = 0.5 * (1.0 - t * t) * (M.SQ_ODD + 2.0 * t)
    jac = np.einsum("btc,btj->bcj", dphi, x) / x.shape[1]
    return phi.mean(axis=1), jac


def _phases(g, drive, y):
    lr = g["lr"]
    beta = float(lr.config.beta)
    target = lr.targets(np.asarray(y))
    free = lr._qualified_phase(drive, None, lr.config.free_steps)
    if not np.all(free.qualified):
        raise LearningPhaseError("free", {"free": free})

    def nudged(sign):
        phase = lr._qualified_phase(drive, free.state, lr.config.nudged_steps, lr.nudge_for(target, sign * beta))
        if not np.all(phase.qualified):
            name = "nudged" if sign > 0 else "opposite"
            raise LearningPhaseError(name, {name: phase})
        return phase

    return free, nudged(1.0), nudged(-1.0)


def front_direction(g, jac, free, nudged, opposite):
    """Descent direction for W, chained from the centered contrast through the sensory weights.

    For a clamped source the contrast added to a synapse is p * (s+ - s-) / (2 beta).
    The same factor times the synaptic weight is the direction added to that source.
    """
    beta = float(g["lr"].config.beta)
    ds = (np.asarray(nudged.state.activation) - np.asarray(opposite.state.activation)) / (2.0 * beta)
    eff = np.asarray(g["lr"].brain.efficacy, float)
    sense = g["path"] == D.PATHS["sense"]
    wrow = np.zeros((g["n"], g["ns"]))
    wrow[g["post"][sense], g["pre"][sense]] = eff[sense]
    dp = ds @ wrow
    return np.einsum("bc,bcj->cj", dp, jac) / len(dp)


def rms_mom_step(delta, W, velocity, eta=D.ETA):
    """M18 rms_mom on one matrix. Returns the updated W and velocity."""
    rms = float(np.sqrt(np.mean(delta ** 2)))
    unit = delta / (rms + 1e-12)
    rel = np.abs(eta * unit) / (np.abs(W) + 1e-8)
    scale = pathway_scale(float(np.median(rel)), target=TARGET_REL)
    step = eta * unit * scale
    vel = MOMENTUM * velocity + (1.0 - MOMENTUM) * step
    return W + vel, vel


def windows_of(seg):
    """(n, 11, 32, 22) raw sub-windows, the input of the fixed square-mean."""
    w = M.windows(np.asarray(seg, np.float64))
    return w.reshape(len(seg), M.N_SUB, M.P, M.NL)


def build_front(init_seed, eta=D.ETA):
    g = D.build("spatial_hier", init_seed, eta=eta)
    g["arm"] = "spatial_hier_learnable_front_rmsmom"
    g["W"] = car_matrix()
    g["W0"] = g["W"].copy()
    g["velocity"] = np.zeros_like(g["W"])
    g["sense_cap"] = D.SENSE_CAP
    return g


def _flat_raw(packed, split):
    x = packed[split]
    y = np.repeat(packed["y" + split], x.shape[1])
    return x.reshape(-1, M.P, M.NL), y


def drive_front(g, x):
    p, jac = powers(g["W"], x)
    return D.drive_of(g, p), p, jac


def train_front(g, packed, subject, seed, U, log=print):
    X, y = _flat_raw(packed, "train")
    rng = np.random.default_rng(24000 + 100 * int(subject) + int(seed))
    nb = max(1, len(X) // D.BATCH)
    refused = projected = 0
    slow, curve = [], []
    t0 = time.time()
    take = np.random.default_rng(17017 + int(subject)).choice(len(X), size=min(32, len(X)), replace=False)
    diag0 = D.diagnose(g, powers(g["W"], X[take])[0], y[take])
    for u in range(U):
        if u % nb == 0:
            perm = rng.permutation(len(X))
        sl = perm[(u % nb) * D.BATCH:(u % nb + 1) * D.BATCH]
        ts = time.time()
        try:
            drive, _p, jac = drive_front(g, X[sl])
            free, nudged, opposite = _phases(g, drive, y[sl])
            edges, neurons = g["lr"].contrast(free.state, nudged.state, opposite.state)
            w_before = np.asarray(g["lr"].brain.efficacy, float).copy()
            g["lr"].apply(float(g["lr"].config.eta) * np.asarray(edges, float),
                          float(g["lr"].config.eta_bias) * np.asarray(neurons, float))
            # chain rule at the weights the contrast was computed with
            eff_now = np.asarray(g["lr"].brain.efficacy, float)
            g["lr"].brain = g["lr"].brain.with_parameters(efficacy=w_before, bias=np.asarray(g["lr"].brain.bias, float))
            delta = front_direction(g, jac, free, nudged, opposite)
            g["lr"].brain = g["lr"].brain.with_parameters(efficacy=eff_now, bias=np.asarray(g["lr"].brain.bias, float))
            g["W"], g["velocity"] = rms_mom_step(delta, g["W"], g["velocity"])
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
            log(f"u={u + 1} refused={refused} proj={projected} med_step={float(np.median(slow)):.3f}s "
                f"Wrel={np.linalg.norm(g['W'] - g['W0']) / np.linalg.norm(g['W0']):.3f} t={time.time() - t0:.0f}")
            curve.append({"u": u + 1, "refused": refused, "t": time.time() - t0})
    diag1 = D.diagnose(g, powers(g["W"], X[take])[0], y[take]) if slow else None
    return _train_record(g, refused, projected, slow, curve, t0, U, diag0, diag1)


def _train_record(g, refused, projected, slow, curve, t0, U, diag0, diag1):
    return {
        "updates": 0 if not slow else int(len(slow)), "refused": refused, "projections": projected,
        "wall_s": time.time() - t0, "median_step_s": float(np.median(slow)) if slow else None,
        "curve": curve, "crashed": bool(not slow or len(slow) < U),
        "diag_init": diag0, "diag_final": diag1,
        "certified_end": bool(D.certificate(g).get("certified")), "free_mass_end": D.free_mass(g),
    }


def train_wide(g, packed, subject, seed, U, log=print):
    return Wide.train(g, packed, subject, seed, U, log=log, crash_s=CRASH_S)


def _existing(arm, subject, seed, U):
    for folder in ("screen", "confirm"):
        p = OUT / folder / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"
        if p.is_file():
            return p
    return None


def _csp(seg, y, W):
    filters = broadband_csp(np.asarray(seg), np.asarray(y))
    U = np.asarray(filters[:CSP_K], float).T
    return {"csp_energy": subspace_energy(W, U), "csp_filters": int(U.shape[1])}


def run_job(subject, arm, seed, U, log=print):
    import hashlib
    t0 = time.time()
    seal = D.seal_or_stop()
    data = D.load_t(subject)
    init = 21000 + 100 * int(subject) + int(seed)
    if arm == "band_hier_wide_uncapped_u500":
        g = Wide.build("band_hier_wide_uncapped", init, eta=D.ETA)
        packed = Wide.pack(data, "band_hier_wide_uncapped")
        xtr, _ = D._flat(packed, "train")
        sense_cond = D.condition_sensory(g, xtr, cap=np.inf)
        sense_cond["sense_cap"] = None
        cert0 = D.certificate(g)
        if not cert0.get("certified"):
            raise RuntimeError(f"init certificate failed: {cert0}")
        tr = train_wide(g, packed, subject, seed, U, log=log)
        te, te_feats, _ = D.evaluate_split(g, packed["val"], packed["yval"], packed["ytrain"])
        tr_sc, tr_feats, _ = D.evaluate_split(g, packed["train"], packed["ytrain"], packed["ytrain"])
        probed = D.probes(tr_feats, packed["ytrain"], te_feats, packed["yval"])
        csp = None
        blob = np.ascontiguousarray(packed["train"]).tobytes() + np.ascontiguousarray(packed["val"]).tobytes()
    elif arm == "spatial_hier_learnable_front_rmsmom":
        g = build_front(init, eta=D.ETA)
        packed = {"ytrain": np.asarray(data["train"]["y"], int), "yval": np.asarray(data["val"]["y"], int),
                  "train": windows_of(data["train"]["seg"]), "val": windows_of(data["val"]["seg"])}
        xtr, _ = _flat_raw(packed, "train")
        p_init = powers(g["W"], xtr)[0]
        # at the CAR init this is spatial_hier's sensory vector
        sense_cond = D.condition_sensory(g, p_init, cap=D.SENSE_CAP)
        cert0 = D.certificate(g)
        if not cert0.get("certified"):
            raise RuntimeError(f"init certificate failed: {cert0}")
        csp0 = _csp(data["train"]["seg"], data["train"]["y"], g["W0"])
        tr = train_front(g, packed, subject, seed, U, log=log)
        csp = {**_csp(data["train"]["seg"], data["train"]["y"], g["W"]), "csp_energy_init": csp0["csp_energy"]}
        def eval_raw(split, ykey):
            x, _y = _flat_raw(packed, split)
            p = powers(g["W"], x)[0]
            # evaluate_split wants (n_trial, 11, 22)
            src = p.reshape(len(packed["y" + split]), M.N_SUB, M.NL)
            return D.evaluate_split(g, src, packed["y" + ykey], packed["ytrain"])
        te, te_feats, _ = eval_raw("val", "val")
        tr_sc, tr_feats, _ = eval_raw("train", "train")
        probed = D.probes(tr_feats, packed["ytrain"], te_feats, packed["yval"])
        blob = np.ascontiguousarray(packed["train"]).tobytes() + np.ascontiguousarray(packed["val"]).tobytes()
    else:
        raise ValueError(arm)
    pred = te.pop("pred")
    wpath = OUT / "weights" / f"{arm}_A{subject:02d}_s{seed}_U{U}.npz"
    D.save_weights(g, wpath)
    if "W" in g:
        z = np.load(wpath)
        tmp = wpath.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, eff=z["eff"], bias=z["bias"], W=g["W"], W0=g["W0"])
        tmp.replace(wpath)
    from ep_eeg.m13_common import env_info, write_receipt
    rec = {
        "stage": "M23D", "split": "val", "subject": int(subject), "arm": arm, "seed": int(seed),
        "U": int(U), "eta": D.ETA, "init_seed": init, "updates": tr["updates"], "crash_s": CRASH_S,
        "cert_init": cert0, "sense_condition": sense_cond, "train": tr, "test": te,
        "train_score": {k: v for k, v in tr_sc.items() if k != "pred"},
        "probes": probed, "pred": pred, "y": np.asarray(packed["yval"]).tolist(),
        "gap_big_minus_argmax": float(probed["big"]["acc_val"] - te["acc"]),
        "csp": csp,
        "front_rel": None if "W" not in g else float(np.linalg.norm(g["W"] - g["W0"]) / (np.linalg.norm(g["W0"]) + 1e-12)),
        "data_sha256": hashlib.sha256(blob).hexdigest(),
        "e_seal": seal, "env": env_info(), "weights": str(wpath.relative_to(ROOT)),
        "wall_s": time.time() - t0, "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    folder = "screen" if int(subject) in SCREEN and int(seed) == 0 else "confirm"
    write_receipt(OUT / folder / f"{arm}_A{subject:02d}_s{seed}_U{U}.json", rec)
    log(f"DONE acc={te['acc']:.4f} k={te['kappa']:.4f} margin={te['margin_mean']:.4f} "
        f"smallLDA={probed['small']['acc_val']:.4f} srcLDA={probed['source']['acc_val']:.4f} "
        f"updates={tr['updates']} crashed={tr['crashed']}")
    return rec


def screen_rows(U=500):
    rows = {}
    for arm in ARMS:
        acc, missing = [], []
        for s in SCREEN:
            path = _existing(arm, s, 0, U)
            if path is None:
                missing.append(s)
                continue
            rec = json.loads(path.read_text())
            acc.append(rec["test"]["acc"])
        if missing:
            rows[arm] = {"missing": missing}
            continue
        mean = float(np.mean(acc))
        rows[arm] = {"acc": acc, "mean": mean, "promote": promotes(mean), "baseline": SPATIAL_HIER_SCREEN,
                     "c_baseline": C_SCREEN}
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
