"""M26D: raise the per-lake drive target, or add M23E's fresh big-lake carry.

T session only. Arm 1 is M25D's per-lake sensory gain with the lock moved
from 1 to 2. Arm 2 keeps the lock at 1 and adds the epoch-fresh causal
envelope from bsl_carry_fresh_half, run for 1500 updates.
"""
from __future__ import annotations
import argparse, hashlib, json, time

import numpy as np

from cadence.learning import LearningPhaseError

from . import m14 as M
from . import m20d as D
from .m16_spatial import broadband_csp
from .m18_synth import subspace_energy
from .m23d import CSP_K, _flat_raw, _phases, build_front, front_direction, powers, rms_mom_step, windows_of
from .m24d import cache_previous, evaluate_causal, refresh_cache
from .m25d import adapt_sense, evaluate, sense_norm

ROOT = D.ROOT
OUT = ROOT / "receipts" / "M26D"
SPATIAL_HIER_SCREEN = 0.5034722222222222
ACC_PROMOTE = SPATIAL_HIER_SCREEN + 0.03
ALPHA = float(np.exp(-0.5))
SLOPE_CHECK = 0.05
CRASH_S = 8.0
# M23E's carried screen mean. A stretch reference, not the promotion line.
M23E_SCREEN = 0.5659722222222222
SPECS = {
    "spatial_hier_learnable_front_per_lake_gain_rms2": {"U": 500, "target": 2.0, "carry": False},
    "spatial_hier_learnable_front_per_lake_gain_carry_u1500": {"U": 1500, "target": 1.0, "carry": True},
}
ARMS = tuple(SPECS)


def promotes(mean_acc, certified=True, crashed=False, slopes=None):
    slope_ok = bool(slopes) and all(s is not None and float(s) > SLOPE_CHECK for s in slopes)
    return bool(mean_acc >= ACC_PROMOTE - 1e-12 and certified and not crashed and slope_ok)


def one_update(g, x, y, h=None):
    """rms_mom on W, then per-lake sensory gain. h is the big-lake carry, or None."""
    p, jac = powers(g["W"], x)
    drive = np.array(D.drive_of(g, p), float)
    if h is not None and g.get("alpha"):
        drive[:, g["big"].ravel()] += float(g["alpha"]) * h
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
    return adapt_sense(g, powers(g["W"], x)[0], g["rms_target"], per_lake=True)


def _operating_rms(g, x):
    from .m25d import neuron_drive_rms
    p = powers(g["W"], x)[0]
    eff = np.asarray(g["lr"].brain.efficacy, float)
    per = [float(np.median(neuron_drive_rms(eff, g, p, row))) for row in g["small"]]
    overall = float(np.median(neuron_drive_rms(eff, g, p, g["small"].ravel())))
    return overall, per


def train(g, X, y, subject, U, log=print, checkpoint=None):
    rng = np.random.default_rng(24000 + 100 * int(subject) + int(g["seed"]))
    nb = max(1, len(X) // D.BATCH)
    refused = projected = refreshes = refresh_failures = 0
    scales, rms_trace, marks = [], [], []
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
            if D.project(g):
                projected += 1
            rms, per = _operating_rms(g, X[sl])
            scales.append(info["scales"])
            if (u + 1) % 50 == 0 or u + 1 == U:
                rms_trace.append({"u": u + 1, "rms": rms, "per_lake": per, "scales": info["scales"]})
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
        if checkpoint is not None and (u + 1) in (500, 1000) and len(slow) == u + 1:
            marks.append(checkpoint(u + 1))
            log(f"checkpoint u={u + 1} acc={marks[-1].get('acc')}")
        if (u + 1) % 250 == 0 or u + 1 == U:
            rel = np.linalg.norm(g["W"] - g["W0"]) / (np.linalg.norm(g["W0"]) + 1e-12)
            log(f"u={u + 1} refused={refused} refresh_fail={refresh_failures} "
                f"med_step={float(np.median(slow)):.3f}s Wrel={rel:.3f} t={time.time() - t0:.0f}")
    diag1 = D.diagnose(g, powers(g["W"], X[take])[0], y[take]) if slow else None
    slope = None if not diag1 else diag1["layers"]["small"]["abs_slope"]
    return {
        "updates": 0 if not slow else int(len(slow)), "refused": refused, "projections": projected,
        "refreshes": refreshes, "refresh_failures": refresh_failures,
        "wall_s": time.time() - t0, "median_step_s": float(np.median(slow)) if slow else None,
        "crashed": bool(not slow or len(slow) < U),
        "diag_init": diag0, "diag_final": diag1, "small_slope": slope,
        "slope_above_0.05": bool(slope is not None and slope > SLOPE_CHECK),
        "gain_scales": scales, "rms_trace": rms_trace,
        "checkpoints": marks,
        "certified_end": bool(D.certificate(g).get("certified")), "free_mass_end": D.free_mass(g),
    }


def _csp(seg, y, W):
    filters = broadband_csp(np.asarray(seg), np.asarray(y))
    basis = np.asarray(filters[:CSP_K], float).T
    return subspace_energy(W, basis)


def _existing(arm, subject, seed, U):
    for folder in ("screen", "confirm"):
        path = OUT / folder / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"
        if path.is_file():
            return path
    return None


def _gain_summary(scales):
    if not scales:
        return None
    arr = np.asarray(scales, float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return {
        "n": int(arr.shape[0]),
        "median": [float(v) for v in np.median(arr, axis=0)],
        "cum_end": [float(v) for v in np.cumprod(arr, axis=0)[-1]],
    }


def run_job(subject, arm, seed, U=None, log=print):
    spec = SPECS[arm]
    U = int(spec["U"] if U is None else U)
    t0 = time.time()
    seal = D.seal_or_stop()
    data = D.load_t(subject)
    g = build_front(21000 + 100 * int(subject) + int(seed), eta=D.ETA)
    g["arm"] = arm
    g["seed"] = int(seed)
    g["per_lake"] = True
    g["rms_target"] = float(spec["target"])
    g["alpha"] = ALPHA if spec["carry"] else 0.0
    trials = {"train": windows_of(data["train"]["seg"]), "val": windows_of(data["val"]["seg"])}
    y = {"train": np.asarray(data["train"]["y"], int), "val": np.asarray(data["val"]["y"], int)}
    X, _ = _flat_raw({"train": trials["train"], "ytrain": y["train"]}, "train")
    p0 = powers(g["W"], X)[0]
    sense = D.condition_sensory(g, p0, cap=D.SENSE_CAP)
    g["sense0"] = [sense_norm(g, row) for row in g["small"]]
    g["sense0_all"] = sense_norm(g)
    cert0 = D.certificate(g)
    if not cert0.get("certified"):
        raise RuntimeError(f"init certificate failed: {cert0}")
    csp0 = _csp(data["train"]["seg"], y["train"], g["W0"])

    def checkpoint(u, g=g, trials=trials, y=y):
        sc, _feats = evaluate_causal(g, trials["val"], y["val"], y["train"])
        return {"u": int(u), "acc": sc["acc"], "kappa": sc["kappa"],
                "settle_rate": sc["settle_rate"], "confusion": sc["confusion"]}

    tr = train(g, X, np.repeat(y["train"], M.N_SUB), subject, U, log=log,
               checkpoint=checkpoint if spec["carry"] else None)
    if spec["carry"]:
        te, te_feats = evaluate_causal(g, trials["val"], y["val"], y["train"])
        tr_sc, tr_feats = evaluate_causal(g, trials["train"], y["train"], y["train"])
    else:
        te, te_feats, _ = evaluate(g, trials["val"], y["val"], y["train"])
        tr_sc, tr_feats, _ = evaluate(g, trials["train"], y["train"], y["train"])
    pred = te.pop("pred")
    tr_sc.pop("pred", None)
    probed = D.probes(tr_feats, y["train"], te_feats, y["val"])
    wpath = OUT / "weights" / f"{arm}_A{subject:02d}_s{seed}_U{U}.npz"
    wpath.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(wpath, eff=np.asarray(g["lr"].brain.efficacy, float),
                        bias=np.asarray(g["lr"].brain.bias, float), W=g["W"], W0=g["W0"])
    from ep_eeg.m13_common import env_info, write_receipt
    scales = tr.pop("gain_scales")
    sense_now = [sense_norm(g, row) for row in g["small"]]
    rec = {
        "stage": "M26D", "split": "val", "subject": int(subject), "arm": arm, "seed": int(seed),
        "U": int(U), "eta": D.ETA, "alpha": float(g["alpha"]), "rms_target": float(spec["target"]),
        "carry": bool(spec["carry"]), "cert_init": cert0, "sense_condition": sense,
        "train": tr, "test": te, "train_score": tr_sc, "probes": probed, "pred": pred,
        "y": y["val"].tolist(),
        "gap_big_minus_argmax": float(probed["big"]["acc_val"] - te["acc"]),
        "csp_energy_init": csp0, "csp_energy": _csp(data["train"]["seg"], y["train"], g["W"]),
        "front_rel": float(np.linalg.norm(g["W"] - g["W0"]) / (np.linalg.norm(g["W0"]) + 1e-12)),
        "sense_rel": float(sense_norm(g) / (g["sense0_all"] + 1e-12)),
        "sense_rel_per_lake": [float(a / (b + 1e-12)) for a, b in zip(sense_now, g["sense0"])],
        "gain": _gain_summary(scales), "small_slope": tr.get("small_slope"),
        "data_sha256": hashlib.sha256(np.ascontiguousarray(trials["train"]).tobytes()
                                      + np.ascontiguousarray(trials["val"]).tobytes()).hexdigest(),
        "e_seal": seal, "env": env_info(), "weights": str(wpath.relative_to(ROOT)),
        "wall_s": time.time() - t0, "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    folder = "screen" if int(subject) in D.SCREEN and int(seed) == 0 else "confirm"
    write_receipt(OUT / folder / f"{arm}_A{subject:02d}_s{seed}_U{U}.json", rec)
    log(f"DONE acc={te['acc']:.4f} k={te['kappa']:.4f} slope={tr.get('small_slope')} "
        f"csp={rec['csp_energy']:.3f} bigLDA={probed['big']['acc_val']:.4f}")
    return rec


def screen_rows():
    rows = {}
    for arm, spec in SPECS.items():
        acc, certs, crashes, slopes, missing = [], [], [], [], []
        for s in D.SCREEN:
            path = _existing(arm, s, 0, spec["U"])
            if path is None:
                missing.append(s)
                continue
            rec = json.loads(path.read_text())
            acc.append(rec["test"]["acc"])
            certs.append(bool(rec["train"]["certified_end"]))
            crashes.append(bool(rec["train"]["crashed"]))
            slopes.append(rec.get("small_slope"))
        if missing:
            rows[arm] = {"missing": missing}
            continue
        mean = float(np.mean(acc))
        ok = all(certs) and not any(crashes)
        rows[arm] = {"acc": acc, "mean": mean, "slopes": slopes, "certified": ok,
                     "promote": promotes(mean, ok, False, slopes)}
    return rows


def _run_missing(arm, subjects, seeds):
    U = SPECS[arm]["U"]
    for seed in seeds:
        for subject in subjects:
            if _existing(arm, subject, seed, U):
                print("exists", arm, subject, seed, flush=True)
                continue
            run_job(subject, arm, seed, log=lambda m, arm=arm, s=subject, seed=seed: print(
                f"[{arm} A{s:02d} s{seed}] {m}", flush=True))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--subject", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--screen", action="store_true")
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    a = ap.parse_args(argv)
    if a.screen:
        for arm in ARMS:
            _run_missing(arm, D.SCREEN, [0])
        print(json.dumps(screen_rows(), indent=2), flush=True)
        return
    if a.confirm:
        winners = [arm for arm, row in screen_rows().items() if row.get("promote")]
        print("winners", winners, flush=True)
        for arm in winners:
            _run_missing(arm, range(1, 10), a.seeds)
        return
    if a.arm is None or a.subject is None:
        ap.error("--arm and --subject are required unless --screen or --confirm")
    run_job(a.subject, a.arm, a.seed, log=print)


if __name__ == "__main__":
    main()
