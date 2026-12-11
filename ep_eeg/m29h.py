"""M29H: row-wise sphere projection of the mu and beta spatial filters.

T session only. After every accepted rms_mom step each row of W_mu and W_beta
is returned to the L2 norm it had at the average-reference initialization.
Log-power then has no radial DC. The per-lake sensory gain and the fresh
half-life carry are unchanged. The two arms differ only in U and in the
screen line.
"""
from __future__ import annotations
import argparse, fcntl, hashlib, json, os, time, warnings

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("MNE_DATA", "/workspace/mne_data")

import numpy as np
from cadence.learning import LearningPhaseError

from . import m20d as D
from . import m21e as E
from . import m22e as F
from . import m28h as H
from .m18_synth import subspace_energy
from .m24e import C_SEED

ARM_500 = "unified_logpower_sphere_w_u500"
ARM_1500 = "unified_logpower_sphere_w_u1500"
ARMS = (ARM_500, ARM_1500)
BARS = {
    ARM_500: {"baseline": 0.6284722222222222, "line": 0.6534722222222222},
    ARM_1500: {"baseline": 0.6736111111111112, "line": 0.6886111111111112},
}
# Published bsl_carry_logpower_mubeta_u1500 nine-subject accuracies. Not retrained.
# Their three-seed mean is 0.5609567901234568, which rounds to the cited 0.5610.
M27E = {
    0: [0.6458333333333334, 0.4479166666666667, 0.6770833333333334, 0.4895833333333333,
        0.34375, 0.3333333333333333, 0.6770833333333334, 0.6979166666666666, 0.6979166666666666],
    1: [0.6354166666666666, 0.4479166666666667, 0.7395833333333334, 0.4166666666666667,
        0.3229166666666667, 0.375, 0.625, 0.7291666666666666, 0.71875],
    2: [0.7083333333333334, 0.4270833333333333, 0.7291666666666666, 0.4479166666666667,
        0.3333333333333333, 0.3958333333333333, 0.6354166666666666, 0.7395833333333334,
        0.7083333333333334],
}
ABS_S_MAX = 2.0
NORM_TOL = 1e-8
ROW_DEAD = 1e-18
SAMPLE_AT = (250, 500, 750, 1000, 1250, 1500)
CKPT_AT = (500, 1000)
OUT = D.ROOT / "receipts" / "M29H"


def u_of(arm):
    if arm == ARM_500:
        return 500
    if arm == ARM_1500:
        return 1500
    raise ValueError(arm)


def project_rows(W, target, fallback):
    """Positive rescaling of each row onto ``target``. A vanished row is copied from ``fallback``."""
    W = np.array(W, float, copy=True)
    norms = np.linalg.norm(W, axis=1)
    dead = norms <= ROW_DEAD
    scale = np.ones(len(W))
    live = ~dead
    scale[live] = np.asarray(target, float)[live] / norms[live]
    W *= scale[:, None]
    if np.any(dead):
        W[dead] = np.asarray(fallback, float)[dead]
    return W, int(dead.sum())


def row_angles(W, W0):
    num = np.sum(W * W0, axis=1)
    den = np.linalg.norm(W, axis=1) * np.linalg.norm(W0, axis=1)
    cos = np.clip(num / np.maximum(den, 1e-18), -1.0, 1.0)
    ang = np.arccos(cos)
    return {"mean": float(ang.mean()), "median": float(np.median(ang)), "max": float(ang.max())}


def norm_error(W, target):
    return float(np.max(np.abs(np.linalg.norm(W, axis=1) - np.asarray(target, float))))


def prepare(subject, seed):
    g = H.prepare(subject, seed)
    g["row_norm_mu"] = np.linalg.norm(g["W_mu0"], axis=1).copy()
    g["row_norm_beta"] = np.linalg.norm(g["W_beta0"], axis=1).copy()
    g["restored_rows"] = 0
    g["arm_m29"] = ARM_500
    return g


def one_update(g, x_mu, x_beta, y, h):
    z, j_mu, j_be = H.encode_flat(g["W_mu"], g["W_beta"], x_mu, x_beta, g["mean"], g["std"])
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
    d_mu, d_be = H.front_deltas(g, j_mu, j_be, nudged, opposite)
    g["lr"].brain = g["lr"].brain.with_parameters(efficacy=eff_now, bias=bias_now)
    g["W_mu"], g["vel_mu"] = H.rms_mom_step(d_mu, g["W_mu"], g["vel_mu"])
    g["W_beta"], g["vel_beta"] = H.rms_mom_step(d_be, g["W_beta"], g["vel_beta"])
    g["W_mu"], n_mu = project_rows(g["W_mu"], g["row_norm_mu"], g["W_mu0"])
    g["W_beta"], n_be = project_rows(g["W_beta"], g["row_norm_beta"], g["W_beta0"])
    g["restored_rows"] += n_mu + n_be
    z2, _, _ = H.encode_flat(g["W_mu"], g["W_beta"], x_mu, x_beta, g["mean"], g["std"])
    return H.adapt_sense(g, z2, H.RMS_TARGET)


def _sample(g, x_mu, x_beta, y, take, u):
    diag = H._diagnose(g, x_mu, x_beta, y, take)
    return {
        "u": int(u),
        "source_abs_s": H._layer(diag, "source", "abs_s"),
        "small_slope": H._layer(diag, "small", "abs_slope"),
        "angle": {"mu": row_angles(g["W_mu"], g["W_mu0"]), "beta": row_angles(g["W_beta"], g["W_beta0"])},
        "norm_error": {"mu": norm_error(g["W_mu"], g["row_norm_mu"]),
                       "beta": norm_error(g["W_beta"], g["row_norm_beta"])},
    }


def train(g, x_mu, x_beta, y, subject, U, log=print, checkpoint=None):
    rng = np.random.default_rng(24000 + 100 * int(subject) + int(g["seed"]))
    n = len(y)
    nb = max(1, n // D.BATCH)
    refused = projected = refreshes = refresh_failures = 0
    scales, rms_trace, slow, trace = [], [], [], []
    cache = np.zeros((n, len(g["big"].ravel())))
    t0 = time.time()
    take = np.random.default_rng(17017 + int(subject)).choice(n, size=min(32, n), replace=False)
    try:
        diag0 = H._diagnose(g, x_mu, x_beta, y, take)
    except Exception as exc:
        diag0 = {"error": str(exc)}
    for u in range(U):
        if u % nb == 0:
            z_all, _, _ = H.encode_flat(g["W_mu"], g["W_beta"], x_mu, x_beta, g["mean"], g["std"])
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
            info = one_update(g, x_mu[sl], x_beta[sl], y[sl], h)
            if D.project(g):
                projected += 1
            scales.append(info["scales"])
            rms_trace.append(H._operating(g, x_mu[sl], x_beta[sl]))
        except LearningPhaseError:
            refused += 1
        slow.append(time.time() - ts)
        if u + 1 == 20:
            med = float(np.median(slow))
            if med > H.CRASH_S or refused > 10:
                log(f"crash-stop u=20 median_step={med:.3f}s refused={refused}")
                break
        snap = None
        want_sample = (u + 1) in SAMPLE_AT
        want_ckpt = checkpoint is not None and (u + 1) in CKPT_AT and (u + 1) < U
        if want_sample or want_ckpt:
            try:
                snap = _sample(g, x_mu, x_beta, y, take, u + 1)
            except Exception as exc:
                snap = {"u": int(u + 1), "error": str(exc), "source_abs_s": None}
            if want_sample:
                trace.append(snap)
            if want_ckpt:
                checkpoint(u + 1, snap)
        if (u + 1) % 250 == 0 or u + 1 == U:
            ang = None if snap is None else snap.get("angle", {}).get("mu", {}).get("mean")
            sabs = None if snap is None else snap.get("source_abs_s")
            log(f"u={u + 1} refused={refused} med_step={float(np.median(slow)):.3f}s "
                f"angle_mu={ang} |s|={sabs} t={time.time() - t0:.0f}")
    diag1 = None
    if slow and len(slow) == U:
        try:
            diag1 = H._diagnose(g, x_mu, x_beta, y, take)
        except Exception as exc:
            diag1 = {"error": str(exc)}
    slope = None if not diag1 or "layers" not in diag1 else diag1["layers"]["small"]["abs_slope"]
    return {
        "updates": 0 if not slow else int(len(slow)), "refused": refused, "projections": projected,
        "refreshes": refreshes, "refresh_failures": refresh_failures,
        "wall_s": time.time() - t0, "median_step_s": float(np.median(slow)) if slow else None,
        "crashed": bool(not slow or len(slow) < U),
        "diag_init": diag0, "diag_final": diag1, "small_slope": slope,
        "source_trace": trace, "gain_scales": scales,
        "rms_trace_last": None if not rms_trace else rms_trace[-1],
        "restored_rows": int(g["restored_rows"]),
        "certified_end": bool(E.certificate_now(g).get("certified")),
    }


def _geometry(g):
    return {
        "angle": {"mu": row_angles(g["W_mu"], g["W_mu0"]), "beta": row_angles(g["W_beta"], g["W_beta0"])},
        "norm_error": {"mu": norm_error(g["W_mu"], g["row_norm_mu"]),
                       "beta": norm_error(g["W_beta"], g["row_norm_beta"])},
        "row_norm": float(g["row_norm_mu"][0]),
    }


def run_job(subject, arm, seed, kind, log=print):
    t0 = time.time()
    U = u_of(arm)
    seal = D.seal_or_stop()
    data = D.load_t(subject)
    g = prepare(subject, seed)
    mu_tr, be_tr = H.band_windows(data["train"]["seg"])
    mu_va, be_va = H.band_windows(data["val"]["seg"])
    xmu, xbe = H.flatten_windows(mu_tr), H.flatten_windows(be_tr)
    zeros, ones = np.zeros(D.NL * 2), np.ones(D.NL * 2)
    raw, _, _ = H.encode_flat(g["W_mu"], g["W_beta"], xmu, xbe, zeros, ones)
    mean, std = H.fit_standardize(raw)
    g["mean"], g["std"] = mean, std
    ztr, _, _ = H.encode_flat(g["W_mu"], g["W_beta"], xmu, xbe, mean, std)
    y = np.repeat(np.asarray(data["train"]["y"], int), D.M.N_SUB)
    yva = np.asarray(data["val"]["y"], int)
    ytr = np.asarray(data["train"]["y"], int)
    sense = D.condition_sensory(g, ztr)
    g["sense0"] = [H.sense_norm(g, row) for row in g["small"]]
    g["sense0_all"] = H.sense_norm(g)
    cert0 = E.certificate_now(g)
    if not cert0.get("certified"):
        raise RuntimeError(f"init certificate failed: {cert0}")
    mu_basis = H._csp_basis(data["train"]["seg"], ytr, *H.MU_BAND)
    be_basis = H._csp_basis(data["train"]["seg"], ytr, *H.BETA_BAND)
    csp0 = {"mu": subspace_energy(g["W_mu0"], mu_basis), "beta": subspace_energy(g["W_beta0"], be_basis)}
    checkpoints = {}

    def on_ckpt(u, snap):
        te, te_feats = F.evaluate(g, H.encode_trials(g, mu_va, be_va), yva, ytr)
        tr_sc, tr_feats = F.evaluate(g, H.encode_trials(g, mu_tr, be_tr), ytr, ytr)
        te.pop("pred", None)
        tr_sc.pop("pred", None)
        checkpoints[str(u)] = {
            "u": int(u), "test": te, "train_acc": tr_sc.get("acc"),
            "probes": D.probes(tr_feats, ytr, te_feats, yva),
            "source_abs_s": snap.get("source_abs_s"), "small_slope": snap.get("small_slope"),
            "angle": snap.get("angle"), "norm_error": snap.get("norm_error"),
            "csp_energy": {"mu": subspace_energy(g["W_mu"], mu_basis),
                           "beta": subspace_energy(g["W_beta"], be_basis)},
        }
        log(f"checkpoint u={u} acc={te.get('acc')} |s|={snap.get('source_abs_s')}")

    ckpt = on_ckpt if arm == ARM_1500 else None
    tr = train(g, xmu, xbe, y, subject, U, log=log, checkpoint=ckpt)
    scales = tr.pop("gain_scales")
    wpath = OUT / "weights" / f"{arm}_A{subject:02d}_s{seed}_U{U}.npz"
    wpath.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        wpath, eff=np.asarray(g["lr"].brain.efficacy, float), bias=np.asarray(g["lr"].brain.bias, float),
        W_mu=g["W_mu"], W_beta=g["W_beta"], W_mu0=g["W_mu0"], W_beta0=g["W_beta0"])
    from ep_eeg.m13_common import env_info, write_receipt
    sense_now = [H.sense_norm(g, row) for row in g["small"]]
    geo = _geometry(g)
    rec = {
        "stage": "M29H", "kind": kind, "arm": arm, "subject": int(subject), "seed": int(seed),
        "U": int(U), "alpha": float(g["alpha"]), "rms_target": H.RMS_TARGET,
        "sphere_rows": True, "per_lake": True,
        "standardize": {"mean": mean, "std": std, "eps": H.EPS, "mu": list(H.MU_BAND), "beta": list(H.BETA_BAND)},
        "cert_init": cert0, "sense_condition": sense, "train": tr,
        "crashed": bool(tr["crashed"]), "certified_end": bool(tr["certified_end"]),
        "symmetry_gap": E.symmetry_gap(g), "small_slope": tr.get("small_slope"),
        "abs_s": {"source": H._layer(tr.get("diag_final"), "source", "abs_s"),
                  "small": H._layer(tr.get("diag_final"), "small", "abs_s"),
                  "big": H._layer(tr.get("diag_final"), "big", "abs_s")},
        "source_trace": tr.get("source_trace"),
        "backward_gain_product": None if not tr.get("diag_final") else tr["diag_final"].get("backward_gain_product"),
        "delta_small_over_outlet": None if not tr.get("diag_final") else tr["diag_final"].get("delta_small_over_outlet"),
        "csp_energy_init": csp0,
        "csp_energy": {"mu": subspace_energy(g["W_mu"], mu_basis), "beta": subspace_energy(g["W_beta"], be_basis)},
        "angle": geo["angle"], "norm_error": geo["norm_error"], "row_norm": geo["row_norm"],
        "restored_rows": tr.get("restored_rows"),
        "checkpoints": checkpoints,
        "sense_rel": float(H.sense_norm(g) / (g["sense0_all"] + 1e-12)),
        "sense_rel_per_lake": [float(a / (b + 1e-12)) for a, b in zip(sense_now, g["sense0"])],
        "gain": H._gain_summary(scales), "rms_trace_last": tr.get("rms_trace_last"),
        "e_seal": seal, "env": env_info(), "weights": str(wpath.relative_to(D.ROOT)),
        "wall_s": time.time() - t0, "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if not tr["crashed"]:
        te, te_feats = F.evaluate(g, H.encode_trials(g, mu_va, be_va), yva, ytr)
        tr_sc, tr_feats = F.evaluate(g, H.encode_trials(g, mu_tr, be_tr), ytr, ytr)
        pred = te.pop("pred")
        tr_sc.pop("pred", None)
        rec.update({
            "test": te, "train_score": tr_sc, "pred": pred, "y": yva.tolist(),
            "probes": D.probes(tr_feats, ytr, te_feats, yva),
            "data_sha256": hashlib.sha256(np.ascontiguousarray(ztr).tobytes()).hexdigest(),
        })
    path = OUT / kind / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"
    write_receipt(path, rec)
    acc = None if "test" not in rec else rec["test"]["acc"]
    log(f"DONE acc={acc} |s|={rec['abs_s']['source']} slope={rec['small_slope']} "
        f"angle_mu={geo['angle']['mu']['mean']:.4f} csp_mu={rec['csp_energy']['mu']:.3f}")
    _ledger(rec)
    return rec


def _ledger(rec):
    path = D.ROOT / "results.tsv"
    test = rec.get("test") or {}
    status = "crash" if rec.get("crashed") else "screen"
    kappa = test.get("kappa", float("nan"))
    acc = test.get("acc", float("nan"))
    settle = test.get("settle_rate", float("nan"))
    row = (f"{rec.get('env', {}).get('commit', 'unknown')}\tM29H\t{rec['arm']}\t"
           f"{kappa:.6f}\t{acc:.6f}\t{settle:.4f}\t{rec['seed']}\t{rec.get('wall_s', float('nan')):.1f}\t"
           f"{status}\tA{rec['subject']:02d} U={rec['U']} {rec['kind']}\n")
    with path.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(row)
        f.flush()
        fcntl.flock(f, fcntl.LOCK_UN)


def _receipt(arm, subject, seed):
    U = u_of(arm)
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
    for key in ("mu", "beta"):
        val = err.get(key)
        if val is None or float(val) > NORM_TOL:
            return False
    return True


def finished(rec):
    if rec is None or rec.get("crashed") or not rec.get("certified_end"):
        return False
    if not rec.get("cert_init", {}).get("certified"):
        return False
    if rec.get("symmetry_gap") != 0.0:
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
    if not _norm_held(rec):
        return False
    return True


def valid_score(rec):
    return finished(rec) and _abs_s_bounded(rec)


def screen_decision():
    report = {"promote": [], "arms": {}}
    for arm in ARMS:
        bar = BARS[arm]
        accs, details, ready = [], [], True
        for subject in D.SCREEN:
            rec, _kind = _receipt(arm, subject, 0)
            if not valid_score(rec):
                ready = False
                details.append({
                    "subject": subject, "missing": rec is None,
                    "crashed": bool(rec and rec.get("crashed")),
                    "acc": None if not rec or "test" not in rec else rec["test"].get("acc"),
                    "slope": None if not rec else rec.get("small_slope"),
                    "source_abs_s": None if not rec else (rec.get("abs_s") or {}).get("source"),
                    "symmetry_gap": None if not rec else rec.get("symmetry_gap"),
                    "norm_error": None if not rec else rec.get("norm_error"),
                    "certified_end": None if not rec else rec.get("certified_end"),
                })
                break
            accs.append(rec["test"]["acc"])
            details.append({
                "subject": subject, "acc": rec["test"]["acc"], "kappa": rec["test"]["kappa"],
                "slope": rec["small_slope"], "source_abs_s": rec["abs_s"]["source"],
                "angle": rec.get("angle"), "csp": rec.get("csp_energy"),
                "big_lda": rec["probes"]["big"]["acc_val"],
            })
        if not ready:
            report["arms"][arm] = {"ready": False, "promote": False, "baseline": bar["baseline"],
                                   "line": bar["line"], "details": details}
            continue
        mean = float(np.mean(accs))
        promote = bool(mean >= bar["line"] - 1e-15)
        report["arms"][arm] = {
            "ready": True, "mean": mean, "acc": accs, "baseline": bar["baseline"], "line": bar["line"],
            "margin": mean - bar["baseline"], "promote": promote, "details": details,
        }
        if promote:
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
        return {"mean": 0.0, "win": 0, "tie": 9, "loss": 0, "p": 1.0}
    w = int((d > 1e-12).sum())
    loss = int((d < -1e-12).sum())
    return {"mean": float(d.mean()), "win": w, "tie": 9 - w - loss, "loss": loss,
            "p": float(wilcoxon(d, alternative="two-sided").pvalue)}


def paired(arm):
    out = {"arm": arm, "seeds": {}}
    for seed in (0, 1, 2):
        got = _nine(arm, seed)
        if got is None:
            out["seeds"][str(seed)] = {"ready": False}
            continue
        got = np.asarray(got, float)
        m27 = np.asarray(M27E[seed], float)
        cvec = np.asarray([D.C_U500[i] for i in range(1, 10)] if seed == 0 else C_SEED[seed], float)
        m26 = np.asarray(H.LOGPOWER[seed], float)
        out["seeds"][str(seed)] = {
            "ready": True, "acc": got.tolist(), "mean": float(got.mean()),
            "versus_m27e": _pack_diff(got - m27), "versus_c": _pack_diff(got - cvec),
            "versus_m26e": _pack_diff(got - m26),
        }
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
        decision = screen_decision()
        if a.arm not in decision["promote"]:
            raise SystemExit(f"{a.arm} is not promoted; confirmation was not started")
        _run_one(a.arm, a.subject, a.seed, "confirm")
        return
    if a.seed != 0 or int(a.subject) not in D.SCREEN:
        raise SystemExit("screen is subjects 1, 3, 8 and seed 0")
    _run_one(a.arm, a.subject, 0, "screen")


if __name__ == "__main__":
    main()
