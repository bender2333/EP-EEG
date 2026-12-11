"""M27D: a larger outlet step, or a freeze of the front after 500 updates.

T session only. Both arms start from M25D per-lake sensory gain at drive RMS 1.
Arm 1 multiplies the outlet contrast by 4 before the synapses are written.
Arm 2 runs that M25D rule for 500 updates, then stops learning W and the
sensory synapses and keeps learning the big lake, the bridges, and the outlet.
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
from .m25d import adapt_sense, evaluate, neuron_drive_rms, one_update as m25_update, sense_norm

ROOT = D.ROOT
OUT = ROOT / "receipts" / "M27D"
SPATIAL_HIER_SCREEN = 0.5034722222222222
ACC_PROMOTE = SPATIAL_HIER_SCREEN + 0.03
SLOPE_CHECK = 0.05
BIG_LDA_CHECK = 0.71875
OUTLET_FACTOR = 4.0
CRASH_S = 8.0
FREEZE_AT = 500
# M25D per-lake screen accuracies. Arm 2 must reproduce them at U=500.
M25_PER_LAKE = {1: 0.5, 3: 0.625, 8: 0.4375}
SPECS = {
    "spatial_hier_learnable_front_per_lake_gain_out4x": {"U": 500, "outlet": True, "freeze": False},
    "spatial_hier_learnable_front_per_lake_gain_critical_period": {"U": 1500, "outlet": False, "freeze": True},
}
ARMS = tuple(SPECS)
_READ = D.PATHS["read"]
_KEEP = (D.PATHS["bridge"], D.PATHS["local_b"], D.PATHS["read"])


def promotes(mean_acc, certified=True, crashed=False, slopes=None, repro_ok=True):
    slope_ok = bool(slopes) and all(s is not None and float(s) > SLOPE_CHECK for s in slopes)
    return bool(mean_acc >= ACC_PROMOTE - 1e-12 and certified and not crashed and slope_ok and repro_ok)


def scale_outlet(edges, neurons, path, out, factor=OUTLET_FACTOR):
    """Multiply the readout contrast and the outlet bias contrast. Nothing else."""
    e = np.array(edges, float, copy=True)
    b = np.array(neurons, float, copy=True)
    e[np.asarray(path) == _READ] *= factor
    b[np.asarray(out, int)] *= factor
    return e, b


def critical_delta(edges, neurons, path, out):
    """Learning step after the freeze: bridges, big-lake recurrence, readout, outlet bias."""
    e = np.where(np.isin(np.asarray(path), _KEEP), np.array(edges, float, copy=True), 0.0)
    b = np.zeros(len(neurons), float)
    idx = np.asarray(out, int)
    b[idx] = np.asarray(neurons, float)[idx]
    return e, b


def _restore_sense(g):
    eff = np.asarray(g["lr"].brain.efficacy, float).copy()
    mask = g["sense_mask"]
    drift = float(np.max(np.abs(eff[mask] - g["sense_frozen"][mask]))) if np.any(mask) else 0.0
    eff[mask] = g["sense_frozen"][mask]
    g["lr"].brain = g["lr"].brain.with_parameters(
        efficacy=eff, bias=np.asarray(g["lr"].brain.bias, float))
    g["W"] = np.array(g["W_frozen"], float, copy=True)
    return drift


def one_update_out4x(g, x, y):
    p, jac = powers(g["W"], x)
    free, nudged, opposite = _phases(g, D.drive_of(g, p), y)
    edges, neurons = g["lr"].contrast(free.state, nudged.state, opposite.state)
    edges, neurons = scale_outlet(edges, neurons, g["path"], g["out"])
    w_before = np.array(g["lr"].brain.efficacy, float)
    g["lr"].apply(float(g["lr"].config.eta) * edges, float(g["lr"].config.eta_bias) * neurons)
    eff_now = np.array(g["lr"].brain.efficacy, float)
    bias_now = np.array(g["lr"].brain.bias, float)
    g["lr"].brain = g["lr"].brain.with_parameters(efficacy=w_before, bias=bias_now)
    delta = front_direction(g, jac, free, nudged, opposite)
    g["lr"].brain = g["lr"].brain.with_parameters(efficacy=eff_now, bias=bias_now)
    g["W"], g["velocity"] = rms_mom_step(delta, g["W"], g["velocity"])
    return adapt_sense(g, powers(g["W"], x)[0], g["rms_target"], per_lake=True)


def one_update_frozen(g, x, y):
    p = powers(g["W_frozen"], x)[0]
    free, nudged, opposite = _phases(g, D.drive_of(g, p), y)
    edges, neurons = g["lr"].contrast(free.state, nudged.state, opposite.state)
    edges, neurons = critical_delta(edges, neurons, g["path"], g["out"])
    g["lr"].apply(float(g["lr"].config.eta) * edges, float(g["lr"].config.eta_bias) * neurons)
    return {"scales": None}


def _operating_rms(g, x):
    p = powers(g["W"], x)[0]
    eff = np.asarray(g["lr"].brain.efficacy, float)
    per = [float(np.median(neuron_drive_rms(eff, g, p, row))) for row in g["small"]]
    overall = float(np.median(neuron_drive_rms(eff, g, p, g["small"].ravel())))
    return overall, per


def _freeze(g):
    g["W_frozen"] = np.array(g["W"], float, copy=True)
    g["sense_frozen"] = np.array(g["lr"].brain.efficacy, float, copy=True)
    g["sense_mask"] = g["path"] == D.PATHS["sense"]
    local = g["path"] == D.PATHS["local_s"]
    g["local_s_frozen"] = np.array(g["sense_frozen"][local], float, copy=True)
    g["local_s_mask"] = local


def _local_s_rel(g):
    if "local_s_frozen" not in g:
        return None
    now = np.asarray(g["lr"].brain.efficacy, float)[g["local_s_mask"]]
    base = g["local_s_frozen"]
    return float(np.linalg.norm(now - base) / (np.linalg.norm(base) + 1e-12))


def train(g, X, y, subject, U, spec, log=print, checkpoint=None):
    rng = np.random.default_rng(24000 + 100 * int(subject) + int(g["seed"]))
    nb = max(1, len(X) // D.BATCH)
    refused = projected = 0
    scales, rms_trace, marks = [], [], []
    sense_drift = []
    slow = []
    t0 = time.time()
    take = np.random.default_rng(17017 + int(subject)).choice(len(X), size=min(32, len(X)), replace=False)
    diag0 = D.diagnose(g, powers(g["W"], X[take])[0], y[take])
    freeze = bool(spec["freeze"])
    for u in range(U):
        if u % nb == 0:
            perm = rng.permutation(len(X))
        sl = perm[(u % nb) * D.BATCH:(u % nb + 1) * D.BATCH]
        ts = time.time()
        phase2 = freeze and u >= FREEZE_AT
        try:
            if phase2:
                one_update_frozen(g, X[sl], y[sl])
            elif spec["outlet"]:
                info = one_update_out4x(g, X[sl], y[sl])
                scales.append(info["scales"])
            else:
                info = m25_update(g, X[sl], y[sl])
                scales.append(info["scales"])
            if D.project(g):
                projected += 1
            if phase2:
                sense_drift.append(_restore_sense(g))
            rms, per = _operating_rms(g, X[sl])
            if (u + 1) % 50 == 0 or u + 1 == U:
                rms_trace.append({"u": u + 1, "rms": rms, "per_lake": per})
        except LearningPhaseError:
            refused += 1
            if D.project(g):
                projected += 1
            if phase2 and "sense_frozen" in g:
                _restore_sense(g)
        slow.append(time.time() - ts)
        if freeze and u + 1 == FREEZE_AT and "W_frozen" not in g:
            _freeze(g)
        if u + 1 == 20:
            med = float(np.median(slow))
            if med > CRASH_S or refused > 10:
                log(f"crash-stop u=20 median_step={med:.3f}s refused={refused}")
                break
        if checkpoint is not None and (u + 1) in (500, 1000, 1500) and len(slow) == u + 1:
            marks.append(checkpoint(u + 1))
            log(f"checkpoint u={u + 1} acc={marks[-1].get('acc')}")
        if (u + 1) % 250 == 0 or u + 1 == U:
            rel = np.linalg.norm(g["W"] - g["W0"]) / (np.linalg.norm(g["W0"]) + 1e-12)
            log(f"u={u + 1} refused={refused} med_step={float(np.median(slow)):.3f}s "
                f"Wrel={rel:.3f} t={time.time() - t0:.0f}")
    diag1 = D.diagnose(g, powers(g["W"], X[take])[0], y[take]) if slow else None
    slope = None if not diag1 else diag1["layers"]["small"]["abs_slope"]
    rel_frozen = None
    if freeze and "W_frozen" in g:
        rel_frozen = float(np.linalg.norm(g["W"] - g["W_frozen"]) / (np.linalg.norm(g["W_frozen"]) + 1e-12))
    return {
        "updates": 0 if not slow else int(len(slow)), "refused": refused, "projections": projected,
        "wall_s": time.time() - t0, "median_step_s": float(np.median(slow)) if slow else None,
        "crashed": bool(not slow or len(slow) < U),
        "diag_init": diag0, "diag_final": diag1, "small_slope": slope,
        "slope_above_0.05": bool(slope is not None and slope > SLOPE_CHECK),
        "gain_scales": scales, "rms_trace": rms_trace, "checkpoints": marks,
        "sense_restore_max": None if not sense_drift else float(np.max(sense_drift)),
        "front_rel_after_freeze": rel_frozen, "local_s_rel_after_freeze": _local_s_rel(g),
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


def _front_rel(g):
    return float(np.linalg.norm(g["W"] - g["W0"]) / (np.linalg.norm(g["W0"]) + 1e-12))


def run_job(subject, arm, seed, log=print):
    spec = SPECS[arm]
    U = int(spec["U"])
    t0 = time.time()
    seal = D.seal_or_stop()
    data = D.load_t(subject)
    g = build_front(21000 + 100 * int(subject) + int(seed), eta=D.ETA)
    g["arm"] = arm
    g["seed"] = int(seed)
    g["per_lake"] = True
    g["rms_target"] = 1.0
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

    def checkpoint(u, g=g, trials=trials, y=y, subject=subject, spec=spec):
        te, te_feats, _ = evaluate(g, trials["val"], y["val"], y["train"])
        tr_sc, tr_feats, _ = evaluate(g, trials["train"], y["train"], y["train"])
        te.pop("pred", None)
        tr_sc.pop("pred", None)
        probed = D.probes(tr_feats, y["train"], te_feats, y["val"])
        row = {
            "u": int(u), "acc": te["acc"], "kappa": te["kappa"], "settle_rate": te["settle_rate"],
            "confusion": te["confusion"], "front_rel": _front_rel(g),
            "sense_rel": float(sense_norm(g) / (g["sense0_all"] + 1e-12)),
            "source": probed["source"]["acc_val"], "small": probed["small"]["acc_val"],
            "big": probed["big"]["acc_val"], "margin_mean": te["margin_mean"],
        }
        if spec["freeze"] and int(u) == FREEZE_AT and int(subject) in M25_PER_LAKE:
            row["repro_target"] = M25_PER_LAKE[int(subject)]
            row["repro_ok"] = abs(float(te["acc"]) - M25_PER_LAKE[int(subject)]) <= 1e-9
        return row

    tr = train(g, X, np.repeat(y["train"], M.N_SUB), subject, U, spec, log=log,
               checkpoint=checkpoint if spec["freeze"] else None)
    te, te_feats, _ = evaluate(g, trials["val"], y["val"], y["train"])
    tr_sc, tr_feats, _ = evaluate(g, trials["train"], y["train"], y["train"])
    pred = te.pop("pred")
    tr_sc.pop("pred", None)
    probed = D.probes(tr_feats, y["train"], te_feats, y["val"])
    wpath = OUT / "weights" / f"{arm}_A{subject:02d}_s{seed}_U{U}.npz"
    wpath.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(wpath, eff=np.asarray(g["lr"].brain.efficacy, float),
                        bias=np.asarray(g["lr"].brain.bias, float), W=np.array(g["W"]), W0=g["W0"])
    from ep_eeg.m13_common import env_info, write_receipt
    scales = tr.pop("gain_scales")
    sense_now = [sense_norm(g, row) for row in g["small"]]
    repro = True
    if spec["freeze"] and int(subject) in M25_PER_LAKE and int(seed) == 0:
        hit = [c for c in tr["checkpoints"] if c["u"] == FREEZE_AT]
        repro = bool(hit) and bool(hit[0].get("repro_ok"))
    rec = {
        "stage": "M27D", "split": "val", "subject": int(subject), "arm": arm, "seed": int(seed),
        "U": U, "eta": D.ETA, "rms_target": 1.0, "outlet_factor": OUTLET_FACTOR if spec["outlet"] else 1.0,
        "freeze_at": FREEZE_AT if spec["freeze"] else None,
        "cert_init": cert0, "sense_condition": sense, "train": tr, "test": te, "train_score": tr_sc,
        "probes": probed, "pred": pred, "y": y["val"].tolist(),
        "gap_big_minus_argmax": float(probed["big"]["acc_val"] - te["acc"]),
        "big_lda_holds": bool(probed["big"]["acc_val"] >= BIG_LDA_CHECK - 1e-12),
        "csp_energy_init": csp0, "csp_energy": _csp(data["train"]["seg"], y["train"], g["W"]),
        "front_rel": _front_rel(g),
        "sense_rel": float(sense_norm(g) / (g["sense0_all"] + 1e-12)),
        "sense_rel_per_lake": [float(a / (b + 1e-12)) for a, b in zip(sense_now, g["sense0"])],
        "gain": _gain_summary(scales), "small_slope": tr.get("small_slope"),
        "repro_ok": repro,
        "data_sha256": hashlib.sha256(np.ascontiguousarray(trials["train"]).tobytes()
                                      + np.ascontiguousarray(trials["val"]).tobytes()).hexdigest(),
        "e_seal": seal, "env": env_info(), "weights": str(wpath.relative_to(ROOT)),
        "wall_s": time.time() - t0, "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    folder = "screen" if int(subject) in D.SCREEN and int(seed) == 0 else "confirm"
    write_receipt(OUT / folder / f"{arm}_A{subject:02d}_s{seed}_U{U}.json", rec)
    log(f"DONE acc={te['acc']:.4f} k={te['kappa']:.4f} slope={tr.get('small_slope')} "
        f"csp={rec['csp_energy']:.3f} bigLDA={probed['big']['acc_val']:.4f} repro={repro}")
    return rec


def screen_rows():
    rows = {}
    for arm, spec in SPECS.items():
        acc, certs, crashes, slopes, repros, missing = [], [], [], [], [], []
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
            repros.append(bool(rec.get("repro_ok", True)))
        if missing:
            rows[arm] = {"missing": missing}
            continue
        mean = float(np.mean(acc))
        ok = all(certs) and not any(crashes)
        rows[arm] = {
            "acc": acc, "mean": mean, "slopes": slopes, "certified": ok,
            "repro_ok": all(repros), "promote": promotes(mean, ok, False, slopes, all(repros)),
        }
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
