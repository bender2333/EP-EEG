"""M33H: one shared Riemannian spatial filter for all seven bands.

T session only. The physical unmixing matrix is the same in every band.
Its rows stay on the unit sphere. Each step sums the seven band gradients,
removes the radial part, and retracts at a median angle of 1e-3 rad.
Arm 1 starts at the row-normalized common average. Arm 2 starts at the
row-normalized 10-20 Hjorth Laplacian copied from M31E.
"""
from __future__ import annotations
import argparse, fcntl, hashlib, json, os, time

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("MNE_DATA", "/workspace/mne_data")

import numpy as np
from cadence.learning import LearningPhaseError

from . import m20d as D
from . import m21e as E
from . import m22e as F
from . import m28h as H
from . import m30h as R
from . import m31h as S
from .m18_synth import subspace_energy
from .m29h import project_rows, row_angles

ARM_CAR = "m33h_shared_W_car_init"
ARM_CSD = "m33h_shared_W_csd_init"
ARMS = (ARM_CAR, ARM_CSD)
THETA = 1e-3
U = 1500
N_BANDS = 7
ABS_S_MAX = 1.0
NORM_TOL = 1e-8
# Frozen in reports/M31E_prereg.md. Orthogonal 10-20 neighbors among the 22 leads.
NEIGHBORS = (
    (3,), (2, 7), (1, 3, 8), (0, 2, 4, 9), (3, 5, 10), (4, 11), (7,),
    (6, 1, 8, 13), (7, 2, 9, 14), (8, 3, 10, 15), (9, 4, 11, 16), (10, 5, 12, 17),
    (11,), (7, 14), (13, 8, 15, 18), (14, 9, 16, 19), (15, 10, 17, 20), (16, 11),
    (14, 19), (18, 15, 20, 21), (19, 16), (19,),
)
M29_SCREEN = 0.7291666666666666
M31_SCREEN = 0.7569444444444445
LINES = {
    ARM_CAR: M29_SCREEN + 0.010,
    ARM_CSD: M31_SCREEN + 0.010,
}
M31E = {
    0: [0.75, 0.4791666666666667, 0.75, 0.46875, 0.4375, 0.40625, 0.71875,
        0.7708333333333334, 0.65625],
    1: [0.7708333333333334, 0.4479166666666667, 0.8333333333333334, 0.46875,
        0.4895833333333333, 0.40625, 0.71875, 0.7708333333333334, 0.6979166666666666],
    2: [0.78125, 0.4375, 0.75, 0.53125, 0.3645833333333333, 0.4375,
        0.7708333333333334, 0.8020833333333334, 0.625],
}
OUT = D.ROOT / "receipts" / "M33H"


def laplacian_matrix():
    """Hjorth operator. Row i is v_i minus the mean of its frozen neighbors."""
    if len(NEIGHBORS) != D.NL:
        raise ValueError("the Laplacian is defined on the 22 EEG leads")
    L = np.zeros((D.NL, D.NL))
    for i, nbrs in enumerate(NEIGHBORS):
        L[i, i] = 1.0
        L[i, list(nbrs)] = -1.0 / len(nbrs)
    return L


def row_normalize(W):
    W = np.array(W, float, copy=True)
    norms = np.linalg.norm(W, axis=1)
    if np.any(norms <= 1e-18):
        raise ValueError("a filter row is zero")
    W /= norms[:, None]
    return W


def initial_W(arm):
    if arm == ARM_CAR:
        raw = H.car_matrix()
    elif arm == ARM_CSD:
        raw = laplacian_matrix()
    else:
        raise ValueError(arm)
    return row_normalize(raw)


def _bind(g):
    g["Ws"] = [g["W"] for _ in range(N_BANDS)]
    g["W0s"] = [g["W0"] for _ in range(N_BANDS)]
    g["row_norms"] = [g["row_norm"] for _ in range(N_BANDS)]


def prepare(subject, seed, arm):
    g = S.prepare(subject, seed, S.ARM_7)
    g["theta"] = float(THETA)
    g["arm_m33"] = arm
    g["band_names"] = S.NAMES7
    g["W0"] = initial_W(arm)
    g["W"] = g["W0"].copy()
    g["row_norm"] = np.ones(D.NL)
    g["restored_rows"] = 0
    _bind(g)
    return g


def one_update(g, xs, y, h):
    z, jacs = R.encode_bands(g["Ws"], xs, g["mean"], g["std"])
    drive = D.drive_of(g, z)
    if g["alpha"] != 0.0:
        drive[:, g["big"].ravel()] += float(g["alpha"]) * h
    free, nudged, opposite = E._phases(g, drive, y)
    edges, neurons = g["lr"].contrast(free.state, nudged.state, opposite.state)
    w_before = np.array(g["lr"].brain.efficacy, float)
    g["lr"].apply(float(g["lr"].config.eta) * np.asarray(edges, float),
                  float(g["lr"].config.eta_bias) * np.asarray(neurons, float))
    eff_now = np.array(g["lr"].brain.efficacy, float)
    bias_now = np.array(g["lr"].brain.bias, float)
    g["lr"].brain = g["lr"].brain.with_parameters(efficacy=w_before, bias=bias_now)
    deltas = R.front_deltas_bands(g, jacs, nudged, opposite)
    g["lr"].brain = g["lr"].brain.with_parameters(efficacy=eff_now, bias=bias_now)
    pooled = np.sum(np.stack(deltas, 0), axis=0)
    step, scale, ang = R.tangent_step(pooled, g["W"], g["theta"])
    updated, nrest = project_rows(g["W"] + step, g["row_norm"], g["W0"])
    g["restored_rows"] += nrest
    g["W"] = updated
    _bind(g)
    z2, _ = R.encode_bands(g["Ws"], xs, g["mean"], g["std"])
    info = H.adapt_sense(g, z2, H.RMS_TARGET)
    info["angles"] = [ang]
    info["tangent_scale"] = scale
    return info


def _angle_pack(g):
    return row_angles(g["W"], g["W0"])


def _norm_error(g):
    return float(np.max(np.abs(np.linalg.norm(g["W"], axis=1) - g["row_norm"])))


def train(g, xs, y, subject, log=print, checkpoint=None):
    rng = np.random.default_rng(24000 + 100 * int(subject) + int(g["seed"]))
    n = len(y)
    nb = max(1, n // D.BATCH)
    refused = projected = refreshes = refresh_failures = 0
    scales, rms_trace, slow, trace, step_angles = [], [], [], [], []
    cache = np.zeros((n, len(g["big"].ravel())))
    t0 = time.time()
    take = np.random.default_rng(17017 + int(subject)).choice(n, size=min(32, n), replace=False)
    try:
        diag0 = D.diagnose(g, R.encode_bands(g["Ws"], [x[take] for x in xs], g["mean"], g["std"])[0], y[take])
    except Exception as exc:
        diag0 = {"error": str(exc)}
    for u in range(U):
        if u % nb == 0:
            z_all, _ = R.encode_bands(g["Ws"], xs, g["mean"], g["std"])
            fresh = F.refresh_cache(g, z_all)
            refreshes += 1
            if fresh is None:
                refresh_failures += 1
            else:
                cache = fresh
            perm = rng.permutation(n)
        sl = perm[(u % nb) * D.BATCH:(u % nb + 1) * D.BATCH]
        ts = time.time()
        try:
            h = E._cache_previous(cache, sl)
            info = one_update(g, [x[sl] for x in xs], y[sl], h)
            if D.project(g):
                projected += 1
            scales.append(info["scales"])
            step_angles.append(info["angles"])
            z_now, _ = R.encode_bands(g["Ws"], [x[sl] for x in xs], g["mean"], g["std"])
            eff = np.asarray(g["lr"].brain.efficacy, float)
            rms_trace.append([float(np.median(H.neuron_drive_rms(eff, g, z_now, row))) for row in g["small"]])
        except LearningPhaseError:
            refused += 1
        slow.append(time.time() - ts)
        if u + 1 == 20:
            med = float(np.median(slow))
            if med > H.CRASH_S or refused > 10:
                log(f"crash-stop u=20 median_step={med:.3f}s refused={refused}")
                break
        snap = None
        want_sample = (u + 1) in R.SAMPLE_AT
        want_ckpt = checkpoint is not None and (u + 1) in (500, 1000) and (u + 1) < U
        if want_sample or want_ckpt:
            try:
                z_s, _ = R.encode_bands(g["Ws"], [x[take] for x in xs], g["mean"], g["std"])
                diag = D.diagnose(g, z_s, y[take])
                ang = _angle_pack(g)
                snap = {"u": int(u + 1), "source_abs_s": H._layer(diag, "source", "abs_s"),
                        "small_slope": H._layer(diag, "small", "abs_slope"),
                        "angle": ang, "mean_angle": ang["mean"], "norm_error": _norm_error(g)}
            except Exception as exc:
                snap = {"u": int(u + 1), "error": str(exc), "source_abs_s": None}
            if want_sample:
                trace.append(snap)
            if want_ckpt:
                checkpoint(u + 1, snap)
        if (u + 1) % 250 == 0 or u + 1 == U:
            sabs = None if snap is None else snap.get("source_abs_s")
            mang = None if snap is None else snap.get("mean_angle")
            log(f"u={u + 1} refused={refused} med_step={float(np.median(slow)):.3f}s "
                f"|s|={sabs} angle={mang} t={time.time() - t0:.0f}")
    diag1 = None
    if slow and len(slow) == U:
        try:
            diag1 = D.diagnose(g, R.encode_bands(g["Ws"], [x[take] for x in xs], g["mean"], g["std"])[0], y[take])
        except Exception as exc:
            diag1 = {"error": str(exc)}
    slope = None if not diag1 or "layers" not in diag1 else diag1["layers"]["small"]["abs_slope"]
    return {
        "updates": 0 if not slow else int(len(slow)), "refused": refused, "projections": projected,
        "refreshes": refreshes, "refresh_failures": refresh_failures,
        "wall_s": time.time() - t0, "median_step_s": float(np.median(slow)) if slow else None,
        "crashed": bool(not slow or len(slow) < U), "diag_init": diag0, "diag_final": diag1,
        "small_slope": slope, "source_trace": trace, "gain_scales": scales, "step_angles": step_angles,
        "rms_trace_last": None if not rms_trace else rms_trace[-1],
        "restored_rows": int(g["restored_rows"]),
        "certified_end": bool(E.certificate_now(g).get("certified")),
    }


def _csp(seg, y, bands, W):
    return {name: subspace_energy(W, H._csp_basis(seg, y, lo, hi))
            for name, (lo, hi) in zip(S.NAMES7, bands)}


def run_job(subject, arm, seed, kind, log=print):
    t0 = time.time()
    bands = S.BANDS7
    seal = D.seal_or_stop()
    data = D.load_t(subject)
    g = prepare(subject, seed, arm)
    wins_tr = R.band_windows(data["train"]["seg"], bands)
    wins_va = R.band_windows(data["val"]["seg"], bands)
    xs = [H.flatten_windows(w) for w in wins_tr]
    width = D.NL * len(bands)
    raw, _ = R.encode_bands(g["Ws"], xs, np.zeros(width), np.ones(width))
    mean, std = raw.mean(0), raw.std(0)
    std = np.where(std < 1e-12, 1.0, std)
    g["mean"], g["std"] = mean, std
    ztr, _ = R.encode_bands(g["Ws"], xs, mean, std)
    y = np.repeat(np.asarray(data["train"]["y"], int), D.M.N_SUB)
    yva, ytr = np.asarray(data["val"]["y"], int), np.asarray(data["train"]["y"], int)
    sense = D.condition_sensory(g, ztr)
    g["sense0_all"] = H.sense_norm(g)
    cert0 = E.certificate_now(g)
    if not cert0.get("certified"):
        raise RuntimeError(f"init certificate failed: {cert0}")
    csp0 = _csp(data["train"]["seg"], ytr, bands, g["W0"])
    checkpoints = {}

    def on_ckpt(u, snap):
        te, te_feats = F.evaluate(g, R.encode_trials(g, wins_va), yva, ytr)
        tr_sc, tr_feats = F.evaluate(g, R.encode_trials(g, wins_tr), ytr, ytr)
        te.pop("pred", None)
        tr_sc.pop("pred", None)
        checkpoints[str(u)] = {
            "u": int(u), "test": te, "train_acc": tr_sc.get("acc"),
            "probes": D.probes(tr_feats, ytr, te_feats, yva),
            "source_abs_s": snap.get("source_abs_s"), "mean_angle": snap.get("mean_angle"),
            "csp_energy": _csp(data["train"]["seg"], ytr, bands, g["W"]),
        }
        log(f"checkpoint u={u} acc={te.get('acc')} train={tr_sc.get('acc')} "
            f"|s|={snap.get('source_abs_s')} angle={snap.get('mean_angle')}")

    tr = train(g, xs, y, subject, log=log, checkpoint=on_ckpt)
    scales, step_angles = tr.pop("gain_scales"), tr.pop("step_angles")
    wpath = OUT / "weights" / f"{arm}_A{subject:02d}_s{seed}_U{U}.npz"
    wpath.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        wpath, W=g["W"], W0=g["W0"],
        eff=np.asarray(g["lr"].brain.efficacy, float),
        bias=np.asarray(g["lr"].brain.bias, float))
    from ep_eeg.m13_common import env_info, write_receipt
    ang = _angle_pack(g)
    ang_arr = np.asarray(step_angles, float) if step_angles else np.zeros((0, 1))
    rec = {
        "stage": "M33H", "kind": kind, "arm": arm, "subject": int(subject), "seed": int(seed),
        "U": U, "theta": float(THETA), "shared_W": True, "n_bands_pooled": N_BANDS,
        "alpha": float(g["alpha"]), "bands": [list(b) for b in bands],
        "cert_init": cert0, "sense_condition": sense, "train": tr,
        "crashed": bool(tr["crashed"]), "certified_end": bool(tr["certified_end"]),
        "symmetry_gap": E.symmetry_gap(g), "small_slope": tr.get("small_slope"),
        "abs_s": {"source": H._layer(tr.get("diag_final"), "source", "abs_s"),
                  "small": H._layer(tr.get("diag_final"), "small", "abs_s"),
                  "big": H._layer(tr.get("diag_final"), "big", "abs_s")},
        "source_trace": tr.get("source_trace"), "angle": ang, "mean_angle": ang["mean"],
        "norm_error": {"shared": _norm_error(g)},
        "step_angle_median": None if ang_arr.size == 0 else float(np.median(ang_arr)),
        "csp_energy_init": csp0, "csp_energy": _csp(data["train"]["seg"], ytr, bands, g["W"]),
        "restored_rows": tr.get("restored_rows"), "checkpoints": checkpoints,
        "sense_rel": float(H.sense_norm(g) / (g["sense0_all"] + 1e-12)),
        "gain": H._gain_summary(scales), "rms_trace_last": tr.get("rms_trace_last"),
        "e_seal": seal, "env": env_info(), "weights": str(wpath.relative_to(D.ROOT)),
        "wall_s": time.time() - t0, "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if not tr["crashed"]:
        te, te_feats = F.evaluate(g, R.encode_trials(g, wins_va), yva, ytr)
        tr_sc, tr_feats = F.evaluate(g, R.encode_trials(g, wins_tr), ytr, ytr)
        pred = te.pop("pred")
        tr_sc.pop("pred", None)
        rec.update({"test": te, "train_score": tr_sc, "pred": pred, "y": yva.tolist(),
                    "probes": D.probes(tr_feats, ytr, te_feats, yva),
                    "data_sha256": hashlib.sha256(np.ascontiguousarray(ztr).tobytes()).hexdigest()})
        rec["trajectory"] = []
        for mark in (500, 1000):
            ck = checkpoints.get(str(mark))
            if ck:
                rec["trajectory"].append({
                    "u": mark, "acc": ck["test"]["acc"], "kappa": ck["test"]["kappa"],
                    "train_acc": ck["train_acc"], "mean_angle": ck["mean_angle"],
                    "source_abs_s": ck["source_abs_s"],
                    "source_lda": ck["probes"]["source"]["acc_val"],
                    "small_lda": ck["probes"]["small"]["acc_val"],
                    "big_lda": ck["probes"]["big"]["acc_val"],
                    "csp_energy": ck["csp_energy"]})
        rec["trajectory"].append({
            "u": U, "acc": te["acc"], "kappa": te["kappa"], "train_acc": tr_sc.get("acc"),
            "mean_angle": rec["mean_angle"], "source_abs_s": rec["abs_s"]["source"],
            "source_lda": rec["probes"]["source"]["acc_val"],
            "small_lda": rec["probes"]["small"]["acc_val"],
            "big_lda": rec["probes"]["big"]["acc_val"],
            "csp_energy": rec["csp_energy"]})
    path = OUT / kind / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"
    write_receipt(path, rec)
    acc = None if "test" not in rec else rec["test"]["acc"]
    log(f"DONE acc={acc} |s|={rec['abs_s']['source']} angle={rec['mean_angle']}")
    _ledger(rec, kind)
    return rec


def _ledger(rec, kind):
    path = D.ROOT / "results.tsv"
    test = rec.get("test") or {}
    status = "crash" if rec.get("crashed") else "screen"
    row = (f"{rec.get('env', {}).get('commit', 'unknown')}\tM33H\t{rec['arm']}\t"
           f"{test.get('kappa', float('nan')):.6f}\t{test.get('acc', float('nan')):.6f}\t"
           f"{test.get('settle_rate', float('nan')):.4f}\t{rec['seed']}\t{rec.get('wall_s', float('nan')):.1f}\t"
           f"{status}\tA{rec['subject']:02d} U={rec['U']} {kind}\n")
    with path.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(row)
        f.flush()
        fcntl.flock(f, fcntl.LOCK_UN)


def _receipt(arm, subject, seed):
    for kind in ("screen", "confirm"):
        path = OUT / kind / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"
        if path.is_file():
            return json.loads(path.read_text()), kind
    return None, None


def _abs_s_bounded(rec):
    final = (rec.get("abs_s") or {}).get("source")
    if final is None or not (float(final) < ABS_S_MAX):
        return False
    for row in rec.get("source_trace") or []:
        val = row.get("source_abs_s")
        if val is None or not (float(val) < ABS_S_MAX):
            return False
    return True


def _norm_held(rec):
    err = rec.get("norm_error") or {}
    return bool(err) and all(val is not None and float(val) <= NORM_TOL for val in err.values())


def finished(rec):
    if rec is None or rec.get("crashed") or not rec.get("certified_end"):
        return False
    if not rec.get("cert_init", {}).get("certified") or rec.get("symmetry_gap") != 0.0:
        return False
    slope = rec.get("small_slope")
    if slope is None or not (float(slope) > H.SLOPE_MIN):
        return False
    test = rec.get("test") or {}
    if test.get("settle_rate", 0) < 0.98:
        return False
    updates = max(int(rec.get("train", {}).get("updates", 1)), 1)
    if rec.get("train", {}).get("refused", 0) / updates > 0.02:
        return False
    return _norm_held(rec)


def valid_score(rec):
    return finished(rec) and _abs_s_bounded(rec)


def screen_decision():
    report = {"promote": [], "arms": {}}
    for arm in ARMS:
        accs, details, ready = [], [], True
        for subject in D.SCREEN:
            rec, _kind = _receipt(arm, subject, 0)
            if not valid_score(rec):
                ready = False
                details.append({"subject": subject, "missing": rec is None,
                                "acc": None if not rec or "test" not in rec else rec["test"].get("acc"),
                                "source_abs_s": None if not rec else (rec.get("abs_s") or {}).get("source"),
                                "mean_angle": None if not rec else rec.get("mean_angle")})
                break
            accs.append(rec["test"]["acc"])
            details.append({"subject": subject, "acc": rec["test"]["acc"], "kappa": rec["test"]["kappa"],
                            "source_abs_s": rec["abs_s"]["source"], "mean_angle": rec.get("mean_angle"),
                            "big_lda": rec["probes"]["big"]["acc_val"],
                            "source_lda": rec["probes"]["source"]["acc_val"]})
        entry = {"ready": ready, "baseline": M29_SCREEN if arm == ARM_CAR else M31_SCREEN,
                 "line": LINES[arm], "promote": False, "details": details}
        if ready:
            mean = float(np.mean(accs))
            entry.update({"mean": mean, "acc": accs, "margin": mean - entry["baseline"],
                          "promote": bool(mean >= LINES[arm] - 1e-15)})
        report["arms"][arm] = entry
        if entry["promote"]:
            report["promote"].append(arm)
    return report


def _nine(arm, seed):
    accs = []
    for subject in range(1, 10):
        rec, _kind = _receipt(arm, subject, seed)
        if not finished(rec):
            return None
        accs.append(rec["test"]["acc"])
    return accs


def _pack_diff(d):
    from scipy.stats import wilcoxon
    d = np.asarray(d, float)
    if np.allclose(d, 0):
        return {"mean": 0.0, "win": 0, "tie": int(d.size), "loss": 0, "p": 1.0}
    w = int((d > 1e-12).sum())
    loss = int((d < -1e-12).sum())
    return {"mean": float(d.mean()), "win": w, "tie": int(d.size) - w - loss, "loss": loss,
            "p": float(wilcoxon(d, alternative="two-sided").pvalue)}


def paired(arm):
    out = {"arm": arm, "seeds": {}, "subject_mean": {"ready": False}}
    got_seeds, base_seeds = [], {k: [] for k in ("m29e", "m31e", "m28e")}
    for seed in (0, 1, 2):
        got = _nine(arm, seed)
        if got is None:
            out["seeds"][str(seed)] = {"ready": False}
            continue
        got = np.asarray(got, float)
        base = {"m29e": np.asarray(S.M29E[seed], float),
                "m31e": np.asarray(M31E[seed], float),
                "m28e": np.asarray(R.M28E[seed], float)}
        got_seeds.append(got)
        for k in base:
            base_seeds[k].append(base[k])
        out["seeds"][str(seed)] = {"ready": True, "acc": got.tolist(), "mean": float(got.mean()),
                                   "versus_m29e": _pack_diff(got - base["m29e"]),
                                   "versus_m31e": _pack_diff(got - base["m31e"]),
                                   "versus_m28e": _pack_diff(got - base["m28e"])}
    if len(got_seeds) == 3:
        got_m = np.mean(np.stack(got_seeds, 0), axis=0)
        out["subject_mean"] = {"ready": True, "acc": got_m.tolist(), "mean": float(got_m.mean())}
        for k, rows in base_seeds.items():
            out["subject_mean"][f"versus_{k}"] = _pack_diff(got_m - np.mean(np.stack(rows, 0), axis=0))
    return out


def _run_one(arm, subject, seed, kind):
    rec, found = _receipt(arm, subject, seed)
    if rec is not None:
        print("exists", arm, subject, seed, found, flush=True)
        return
    run_job(subject, arm, seed, kind, log=lambda m, arm=arm, s=subject, seed=seed: print(
        f"[{arm} A{s:02d} s{seed}] {m}", flush=True))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("screen")
    s.add_argument("--arm", required=True, choices=ARMS)
    s.add_argument("--subject", type=int, required=True)
    s.add_argument("--seed", type=int, default=0)
    c = sub.add_parser("confirm")
    c.add_argument("--arm", required=True, choices=ARMS)
    c.add_argument("--subject", type=int, required=True)
    c.add_argument("--seed", type=int, required=True)
    sub.add_parser("decide")
    p = sub.add_parser("paired")
    p.add_argument("--arm", choices=ARMS)
    a = ap.parse_args(argv)
    if a.cmd == "decide":
        print(json.dumps(screen_decision(), indent=2))
        return
    if a.cmd == "paired":
        arms = ARMS if a.arm is None else (a.arm,)
        print(json.dumps({arm: paired(arm) for arm in arms}, indent=2))
        return
    if a.cmd == "confirm":
        if a.arm not in screen_decision()["promote"]:
            raise SystemExit(f"{a.arm} is not promoted; confirmation was not started")
        _run_one(a.arm, a.subject, a.seed, "confirm")
        return
    if a.seed != 0 or int(a.subject) not in D.SCREEN:
        raise SystemExit("screen is subjects 1, 3, 8 and seed 0")
    _run_one(a.arm, a.subject, 0, "screen")


if __name__ == "__main__":
    main()
