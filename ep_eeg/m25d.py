"""M25D: homeostatic gain on the one-way sensory synapses, not on W.

T session only. W keeps every accepted rms_mom step. After that step a positive
scalar returns the small-lake linear-drive RMS to 1. Arm 2 gives each of the
three small lakes its own scalar.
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

ROOT = D.ROOT
OUT = ROOT / "receipts" / "M25D"
ARMS = ("spatial_hier_learnable_front_sense_gain", "spatial_hier_learnable_front_per_lake_gain")
SCREEN = D.SCREEN
SPATIAL_HIER_SCREEN = 0.5034722222222222
ACC_PROMOTE = SPATIAL_HIER_SCREEN + 0.03
RMS_TARGET = 1.0
SLOPE_CHECK = 0.05
CRASH_S = 8.0


def promotes(mean_acc, certified=True, crashed=False):
    return bool(mean_acc >= ACC_PROMOTE - 1e-12 and certified and not crashed)


def _sense_mask(g, neurons=None):
    sense = g["path"] == D.PATHS["sense"]
    if neurons is None:
        return sense
    return sense & np.isin(g["post"], np.asarray(neurons, int).ravel())


def neuron_drive_rms(eff, g, p, neurons):
    pre, post = g["pre"], g["post"]
    out = []
    for neuron in np.asarray(neurons, int).ravel():
        m = _sense_mask(g, [int(neuron)])
        drive = p[:, pre[m]] @ eff[m]
        out.append(float(np.sqrt(np.mean(drive ** 2))))
    return out


def adapt_sense(g, p, target, per_lake):
    """Multiply sensory synapses by a positive scalar. W is not touched."""
    eff = np.asarray(g["lr"].brain.efficacy, float).copy()
    groups = [row for row in g["small"]] if per_lake else [g["small"].ravel()]
    scales = []
    for neurons in groups:
        med = float(np.median(neuron_drive_rms(eff, g, p, neurons)))
        scale = 1.0 if med <= 1e-18 else float(target / med)
        eff = np.where(_sense_mask(g, neurons), eff * scale, eff)
        scales.append(scale)
    g["lr"].brain = g["lr"].brain.with_parameters(
        efficacy=eff, bias=np.asarray(g["lr"].brain.bias, float))
    per = [float(np.median(neuron_drive_rms(eff, g, p, row))) for row in g["small"]]
    return {
        "scales": scales,
        "rms_median": float(np.median(neuron_drive_rms(eff, g, p, g["small"].ravel()))),
        "rms_per_lake": per,
    }


def sense_norm(g, neurons=None):
    eff = np.asarray(g["lr"].brain.efficacy, float)
    return float(np.linalg.norm(eff[_sense_mask(g, neurons)]))


def one_update(g, x, y):
    p, jac = powers(g["W"], x)
    free, nudged, opposite = _phases(g, D.drive_of(g, p), y)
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
    return adapt_sense(g, powers(g["W"], x)[0], g["rms_target"], g["per_lake"])


def _operating_rms(g, x):
    p = powers(g["W"], x)[0]
    eff = np.asarray(g["lr"].brain.efficacy, float)
    per = [float(np.median(neuron_drive_rms(eff, g, p, row))) for row in g["small"]]
    overall = float(np.median(neuron_drive_rms(eff, g, p, g["small"].ravel())))
    return overall, per


def train(g, X, y, subject, U, log=print):
    rng = np.random.default_rng(24000 + 100 * int(subject) + int(g["seed"]))
    nb = max(1, len(X) // D.BATCH)
    refused = projected = 0
    scales, rms_trace = [], []
    slow = []
    t0 = time.time()
    take = np.random.default_rng(17017 + int(subject)).choice(len(X), size=min(32, len(X)), replace=False)
    diag0 = D.diagnose(g, powers(g["W"], X[take])[0], y[take])
    for u in range(U):
        if u % nb == 0:
            perm = rng.permutation(len(X))
        sl = perm[(u % nb) * D.BATCH:(u % nb + 1) * D.BATCH]
        ts = time.time()
        try:
            info = one_update(g, X[sl], y[sl])
            if D.project(g):
                projected += 1
            rms, per = _operating_rms(g, X[sl])
            scales.append(info["scales"])
            rms_trace.append({"rms": rms, "per_lake": per})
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
            rel = np.linalg.norm(g["W"] - g["W0"]) / (np.linalg.norm(g["W0"]) + 1e-12)
            gain = None if not scales else scales[-1]
            log(f"u={u + 1} refused={refused} med_step={float(np.median(slow)):.3f}s "
                f"Wrel={rel:.3f} gain={gain} t={time.time() - t0:.0f}")
    diag1 = D.diagnose(g, powers(g["W"], X[take])[0], y[take]) if slow else None
    slope = None if not diag1 else diag1["layers"]["small"]["abs_slope"]
    return {
        "updates": 0 if not slow else int(len(slow)), "refused": refused, "projections": projected,
        "wall_s": time.time() - t0, "median_step_s": float(np.median(slow)) if slow else None,
        "crashed": bool(not slow or len(slow) < U),
        "diag_init": diag0, "diag_final": diag1, "small_slope": slope,
        "slope_above_0.05": bool(slope is not None and slope > SLOPE_CHECK),
        "gain_scales": scales, "rms_trace_last": None if not rms_trace else rms_trace[-1],
        "rms_trace_median": None if not rms_trace else float(np.median([r["rms"] for r in rms_trace])),
        "certified_end": bool(D.certificate(g).get("certified")), "free_mass_end": D.free_mass(g),
    }


def evaluate(g, trials, y, ytr):
    p = powers(g["W"], trials.reshape(-1, M.P, M.NL))[0]
    return D.evaluate_split(g, p.reshape(len(y), M.N_SUB, M.NL), y, ytr)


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
    cum = np.cumprod(arr, axis=0)
    return {
        "n": int(arr.shape[0]),
        "median": [float(v) for v in np.median(arr, axis=0)],
        "cum_end": [float(v) for v in cum[-1]],
    }


def run_job(subject, arm, seed, U, log=print):
    t0 = time.time()
    seal = D.seal_or_stop()
    data = D.load_t(subject)
    g = build_front(21000 + 100 * int(subject) + int(seed), eta=D.ETA)
    g["arm"] = arm
    g["seed"] = int(seed)
    g["per_lake"] = arm == "spatial_hier_learnable_front_per_lake_gain"
    g["rms_target"] = RMS_TARGET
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
    tr = train(g, X, np.repeat(y["train"], M.N_SUB), subject, U, log=log)
    te, te_feats, _ = evaluate(g, trials["val"], y["val"], y["train"])
    tr_sc, tr_feats, _ = evaluate(g, trials["train"], y["train"], y["train"])
    pred = te.pop("pred")
    tr_sc.pop("pred", None)
    probed = D.probes(tr_feats, y["train"], te_feats, y["val"])
    scales = tr.pop("gain_scales")
    wpath = OUT / "weights" / f"{arm}_A{subject:02d}_s{seed}_U{U}.npz"
    wpath.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        wpath, eff=np.asarray(g["lr"].brain.efficacy, float),
        bias=np.asarray(g["lr"].brain.bias, float), W=g["W"], W0=g["W0"])
    from ep_eeg.m13_common import env_info, write_receipt
    sense_now = [sense_norm(g, row) for row in g["small"]]
    rec = {
        "stage": "M25D", "split": "val", "subject": int(subject), "arm": arm, "seed": int(seed),
        "U": int(U), "eta": D.ETA, "per_lake": bool(g["per_lake"]), "rms_target": RMS_TARGET,
        "cert_init": cert0, "sense_condition": sense, "train": tr, "test": te, "train_score": tr_sc,
        "probes": probed, "pred": pred, "y": y["val"].tolist(),
        "gap_big_minus_argmax": float(probed["big"]["acc_val"] - te["acc"]),
        "csp_energy_init": csp0, "csp_energy": _csp(data["train"]["seg"], y["train"], g["W"]),
        "front_rel": float(np.linalg.norm(g["W"] - g["W0"]) / (np.linalg.norm(g["W0"]) + 1e-12)),
        "sense_rel": float(sense_norm(g) / (g["sense0_all"] + 1e-12)),
        "sense_rel_per_lake": [float(a / (b + 1e-12)) for a, b in zip(sense_now, g["sense0"])],
        "gain": _gain_summary(scales), "gain_trajectory": scales,
        "small_slope": tr.get("small_slope"),
        "data_sha256": hashlib.sha256(np.ascontiguousarray(trials["train"]).tobytes()
                                      + np.ascontiguousarray(trials["val"]).tobytes()).hexdigest(),
        "e_seal": seal, "env": env_info(), "weights": str(wpath.relative_to(ROOT)),
        "wall_s": time.time() - t0, "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    folder = "screen" if int(subject) in SCREEN and int(seed) == 0 else "confirm"
    write_receipt(OUT / folder / f"{arm}_A{subject:02d}_s{seed}_U{U}.json", rec)
    log(f"DONE acc={te['acc']:.4f} k={te['kappa']:.4f} slope={tr.get('small_slope')} "
        f"csp={rec['csp_energy']:.3f} bigLDA={probed['big']['acc_val']:.4f} sense_rel={rec['sense_rel']:.3f}")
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
