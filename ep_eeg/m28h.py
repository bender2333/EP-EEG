"""M28H: log-power mu and beta, each with its own spatial filter, plus per-lake gain.

T session only. W_mu and W_beta start at the common-average reference, so the
standardized log-power matches bsl_carry_logpower_mubeta before the first
update. After each accepted step a positive scalar on the one-way sensory
synapses returns each small lake's linear-drive RMS median to 1. The big-lake
carry is the fresh half-life cache. The two arms differ only in U.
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
from .m18_fix import MOMENTUM, TARGET_REL, pathway_scale
from .m18_synth import subspace_energy
from .m24e import C_SEED
from .m26e import EPS, MU_BAND, BETA_BAND, build_mubeta, fit_standardize

ARM_500 = "unified_logpower_mubeta_per_lake_gain_u500"
ARM_1500 = "unified_logpower_mubeta_per_lake_gain_u1500"
ARMS = (ARM_500, ARM_1500)
BASELINE = 0.6284722222222222
PROMOTE_AT = BASELINE + 0.025
RMS_TARGET = 1.0
SLOPE_MIN = 0.05
CSP_K = 4
CRASH_S = 8.0
OUT = D.ROOT / "receipts" / "M28H"
# Published bsl_carry_logpower_mubeta nine-subject accuracies. Not retrained.
LOGPOWER = {
    0: [0.5520833333333334, 0.3958333333333333, 0.6458333333333334, 0.3854166666666667,
        0.3333333333333333, 0.3125, 0.5729166666666666, 0.6875, 0.65625],
    1: [0.6354166666666666, 0.4270833333333333, 0.71875, 0.53125, 0.3229166666666667,
        0.3333333333333333, 0.6041666666666666, 0.6770833333333334, 0.6145833333333334],
    2: [0.6041666666666666, 0.40625, 0.6875, 0.3854166666666667, 0.28125,
        0.4479166666666667, 0.5729166666666666, 0.6458333333333334, 0.6666666666666666],
}


def u_of(arm):
    if arm == ARM_500:
        return 500
    if arm == ARM_1500:
        return 1500
    raise ValueError(arm)


def car_matrix():
    """Gain-1 average reference. This is the operator inside M26E's log-power."""
    n = D.NL
    return np.eye(n) - np.ones((n, n)) / n


def band_windows(seg):
    """(n, 22, 750) -> mu, beta arrays (n, 11, 125, 22). No standardization."""
    from eval.preprocess import subwindows
    seg = np.asarray(seg, np.float64)
    out = []
    for lo, hi in (MU_BAND, BETA_BAND):
        sw = subwindows(D.bandpass(seg, lo, hi))
        if sw.shape[-1] != 125 or sw.shape[-2] != D.NL:
            raise RuntimeError(f"unexpected subwindow shape {sw.shape}")
        out.append(np.ascontiguousarray(np.transpose(sw, (0, 1, 3, 2))))
    return out[0], out[1]


def flatten_windows(x):
    n, sub, time, lead = x.shape
    return np.ascontiguousarray(x.reshape(n * sub, time, lead))


def _log_jac(W, x, mean, std):
    """Standardized log-power of W x, and d(z)/dW. x is (batch, time, lead)."""
    v = np.einsum("cj,btj->btc", W, x)
    power = np.mean(v * v, axis=1)
    z = (np.log(EPS + power) - mean) / std
    inv = (1.0 / (EPS + power)) / std
    grad = (2.0 / x.shape[1]) * v * inv[:, None, :]
    jac = np.einsum("btc,btj->bcj", grad, x)
    return z, jac


def encode_flat(W_mu, W_beta, x_mu, x_beta, mean, std):
    z_mu, j_mu = _log_jac(W_mu, x_mu, mean[:D.NL], std[:D.NL])
    z_be, j_be = _log_jac(W_beta, x_beta, mean[D.NL:], std[D.NL:])
    return np.concatenate([z_mu, z_be], axis=1), j_mu, j_be


def encode_trials(g, x_mu, x_beta):
    z, _, _ = encode_flat(
        g["W_mu"], g["W_beta"], flatten_windows(x_mu), flatten_windows(x_beta), g["mean"], g["std"])
    return z.reshape(x_mu.shape[0], x_mu.shape[1], D.NL * 2)


def prepare(subject, seed):
    g = build_mubeta(21000 + 100 * int(subject) + int(seed))
    g["leak"] = np.ones(g["n"], float)
    g["alpha"] = F.ALPHA_HALF
    W0 = car_matrix()
    g["W_mu"] = W0.copy()
    g["W_beta"] = W0.copy()
    g["W_mu0"] = W0.copy()
    g["W_beta0"] = W0.copy()
    g["vel_mu"] = np.zeros_like(W0)
    g["vel_beta"] = np.zeros_like(W0)
    g["seed"] = int(seed)
    g["arm_m28"] = "unified_logpower_mubeta_per_lake_gain"
    return g


def _sense_mask(g, neurons):
    sense = g["path"] == D.PATHS["sense"]
    return sense & np.isin(g["post"], np.asarray(neurons, int).ravel())


def neuron_drive_rms(eff, g, sources, neurons):
    pre = g["pre"]
    out = []
    for neuron in np.asarray(neurons, int).ravel():
        m = _sense_mask(g, [int(neuron)])
        drive = sources[:, pre[m]] @ eff[m]
        out.append(float(np.sqrt(np.mean(drive ** 2))))
    return out


def adapt_sense(g, sources, target):
    """One positive scalar per small lake. W is not touched."""
    eff = np.asarray(g["lr"].brain.efficacy, float).copy()
    scales = []
    for neurons in g["small"]:
        med = float(np.median(neuron_drive_rms(eff, g, sources, neurons)))
        scale = 1.0 if med <= 1e-18 else float(target / med)
        eff = np.where(_sense_mask(g, neurons), eff * scale, eff)
        scales.append(scale)
    g["lr"].brain = g["lr"].brain.with_parameters(
        efficacy=eff, bias=np.asarray(g["lr"].brain.bias, float))
    per = [float(np.median(neuron_drive_rms(eff, g, sources, row))) for row in g["small"]]
    return {"scales": scales, "rms_per_lake": per,
            "rms_median": float(np.median(neuron_drive_rms(eff, g, sources, g["small"].ravel())))}


def sense_norm(g, neurons=None):
    eff = np.asarray(g["lr"].brain.efficacy, float)
    mask = g["path"] == D.PATHS["sense"] if neurons is None else _sense_mask(g, neurons)
    return float(np.linalg.norm(eff[mask]))


def rms_mom_step(delta, W, velocity, eta=D.ETA):
    rms = float(np.sqrt(np.mean(delta ** 2)))
    unit = delta / (rms + 1e-12)
    rel = np.abs(eta * unit) / (np.abs(W) + 1e-8)
    scale = pathway_scale(float(np.median(rel)), target=TARGET_REL)
    step = eta * unit * scale
    vel = MOMENTUM * velocity + (1.0 - MOMENTUM) * step
    return W + vel, vel


def front_deltas(g, jac_mu, jac_beta, nudged, opposite):
    beta = float(g["lr"].config.beta)
    ds = (np.asarray(nudged.state.activation) - np.asarray(opposite.state.activation)) / (2.0 * beta)
    eff = np.asarray(g["lr"].brain.efficacy, float)
    sense = g["path"] == D.PATHS["sense"]
    wrow = np.zeros((g["n"], g["ns"]))
    wrow[g["post"][sense], g["pre"][sense]] = eff[sense]
    dp = ds @ wrow
    n = len(dp)
    d_mu = np.einsum("bc,bcj->cj", dp[:, :D.NL], jac_mu) / n
    d_be = np.einsum("bc,bcj->cj", dp[:, D.NL:], jac_beta) / n
    return d_mu, d_be


def one_update(g, x_mu, x_beta, y, h):
    z, j_mu, j_be = encode_flat(g["W_mu"], g["W_beta"], x_mu, x_beta, g["mean"], g["std"])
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
    d_mu, d_be = front_deltas(g, j_mu, j_be, nudged, opposite)
    g["lr"].brain = g["lr"].brain.with_parameters(efficacy=eff_now, bias=bias_now)
    g["W_mu"], g["vel_mu"] = rms_mom_step(d_mu, g["W_mu"], g["vel_mu"])
    g["W_beta"], g["vel_beta"] = rms_mom_step(d_be, g["W_beta"], g["vel_beta"])
    z2, _, _ = encode_flat(g["W_mu"], g["W_beta"], x_mu, x_beta, g["mean"], g["std"])
    return adapt_sense(g, z2, RMS_TARGET)


def _operating(g, x_mu, x_beta):
    z, _, _ = encode_flat(g["W_mu"], g["W_beta"], x_mu, x_beta, g["mean"], g["std"])
    eff = np.asarray(g["lr"].brain.efficacy, float)
    per = [float(np.median(neuron_drive_rms(eff, g, z, row))) for row in g["small"]]
    return per


def _diagnose(g, x_mu, x_beta, y, take):
    z, _, _ = encode_flat(g["W_mu"], g["W_beta"], x_mu[take], x_beta[take], g["mean"], g["std"])
    return D.diagnose(g, z, y[take])


def _rel(W, W0):
    return float(np.linalg.norm(W - W0) / (np.linalg.norm(W0) + 1e-12))


def train(g, x_mu, x_beta, y, subject, U, log=print):
    rng = np.random.default_rng(24000 + 100 * int(subject) + int(g["seed"]))
    n = len(y)
    nb = max(1, n // D.BATCH)
    refused = projected = refreshes = refresh_failures = 0
    scales, rms_trace, slow = [], [], []
    cache = np.zeros((n, len(g["big"].ravel())))
    t0 = time.time()
    take = np.random.default_rng(17017 + int(subject)).choice(n, size=min(32, n), replace=False)
    try:
        diag0 = _diagnose(g, x_mu, x_beta, y, take)
    except Exception as exc:
        diag0 = {"error": str(exc)}
    for u in range(U):
        if u % nb == 0:
            z_all, _, _ = encode_flat(g["W_mu"], g["W_beta"], x_mu, x_beta, g["mean"], g["std"])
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
            per = _operating(g, x_mu[sl], x_beta[sl])
            scales.append(info["scales"])
            rms_trace.append(per)
        except LearningPhaseError:
            refused += 1
        slow.append(time.time() - ts)
        if u + 1 == 20:
            med = float(np.median(slow))
            if med > CRASH_S or refused > 10:
                log(f"crash-stop u=20 median_step={med:.3f}s refused={refused}")
                break
        if (u + 1) % 250 == 0 or u + 1 == U:
            log(f"u={u + 1} refused={refused} refresh_fail={refresh_failures} "
                f"med_step={float(np.median(slow)):.3f}s Wmu={_rel(g['W_mu'], g['W_mu0']):.3f} "
                f"Wbe={_rel(g['W_beta'], g['W_beta0']):.3f} t={time.time() - t0:.0f}")
    diag1 = None
    if slow and len(slow) == U:
        try:
            diag1 = _diagnose(g, x_mu, x_beta, y, take)
        except Exception as exc:
            diag1 = {"error": str(exc)}
    slope = None if not diag1 or "layers" not in diag1 else diag1["layers"]["small"]["abs_slope"]
    return {
        "updates": 0 if not slow else int(len(slow)), "refused": refused, "projections": projected,
        "refreshes": refreshes, "refresh_failures": refresh_failures,
        "wall_s": time.time() - t0, "median_step_s": float(np.median(slow)) if slow else None,
        "crashed": bool(not slow or len(slow) < U),
        "diag_init": diag0, "diag_final": diag1, "small_slope": slope,
        "gain_scales": scales, "rms_trace_last": None if not rms_trace else rms_trace[-1],
        "certified_end": bool(E.certificate_now(g).get("certified")),
    }


def _csp_basis(seg, y, lo, hi):
    from mne.decoding import CSP
    x = D.bandpass(np.asarray(seg, np.float64), lo, hi)
    n = min(D.NL, int(len(y)) - 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        filters = np.asarray(CSP(n_components=n, log=False).fit(x, np.asarray(y)).filters_, float)
    if filters.ndim != 2 or filters.shape[1] != D.NL:
        raise RuntimeError(f"unexpected CSP filters {filters.shape}")
    return filters[:CSP_K].T


def _gain_summary(scales):
    if not scales:
        return None
    arr = np.asarray(scales, float)
    cum = np.cumprod(arr, axis=0)
    return {"n": int(arr.shape[0]), "median": [float(v) for v in np.median(arr, axis=0)],
            "cum_end": [float(v) for v in cum[-1]]}


def _layer(diag, name, key):
    if not diag or "layers" not in diag:
        return None
    return diag["layers"][name][key]


def run_job(subject, arm, seed, kind, log=print):
    t0 = time.time()
    U = u_of(arm)
    seal = D.seal_or_stop()
    data = D.load_t(subject)
    g = prepare(subject, seed)
    mu_tr, be_tr = band_windows(data["train"]["seg"])
    mu_va, be_va = band_windows(data["val"]["seg"])
    xmu, xbe = flatten_windows(mu_tr), flatten_windows(be_tr)
    zeros, ones = np.zeros(D.NL * 2), np.ones(D.NL * 2)
    raw, _, _ = encode_flat(g["W_mu"], g["W_beta"], xmu, xbe, zeros, ones)
    mean, std = fit_standardize(raw)
    g["mean"], g["std"] = mean, std
    ztr, _, _ = encode_flat(g["W_mu"], g["W_beta"], xmu, xbe, mean, std)
    y = np.repeat(np.asarray(data["train"]["y"], int), D.M.N_SUB)
    yva = np.asarray(data["val"]["y"], int)
    sense = D.condition_sensory(g, ztr)
    g["sense0"] = [sense_norm(g, row) for row in g["small"]]
    g["sense0_all"] = sense_norm(g)
    cert0 = E.certificate_now(g)
    if not cert0.get("certified"):
        raise RuntimeError(f"init certificate failed: {cert0}")
    ytr = np.asarray(data["train"]["y"], int)
    mu_basis = _csp_basis(data["train"]["seg"], ytr, *MU_BAND)
    be_basis = _csp_basis(data["train"]["seg"], ytr, *BETA_BAND)
    csp0 = {"mu": subspace_energy(g["W_mu0"], mu_basis), "beta": subspace_energy(g["W_beta0"], be_basis)}
    tr = train(g, xmu, xbe, y, subject, U, log=log)
    scales = tr.pop("gain_scales")
    wpath = OUT / "weights" / f"{arm}_A{subject:02d}_s{seed}_U{U}.npz"
    wpath.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        wpath, eff=np.asarray(g["lr"].brain.efficacy, float), bias=np.asarray(g["lr"].brain.bias, float),
        W_mu=g["W_mu"], W_beta=g["W_beta"], W_mu0=g["W_mu0"], W_beta0=g["W_beta0"])
    from ep_eeg.m13_common import env_info, write_receipt
    sense_now = [sense_norm(g, row) for row in g["small"]]
    rec = {
        "stage": "M28H", "kind": kind, "arm": arm, "subject": int(subject), "seed": int(seed),
        "U": int(U), "alpha": float(g["alpha"]), "rms_target": RMS_TARGET,
        "separate_filters": True, "per_lake": True,
        "standardize": {"mean": mean, "std": std, "eps": EPS, "mu": list(MU_BAND), "beta": list(BETA_BAND)},
        "cert_init": cert0, "sense_condition": sense, "train": tr,
        "crashed": bool(tr["crashed"]), "certified_end": bool(tr["certified_end"]),
        "symmetry_gap": E.symmetry_gap(g), "small_slope": tr.get("small_slope"),
        "abs_s": {"source": _layer(tr.get("diag_final"), "source", "abs_s"),
                  "small": _layer(tr.get("diag_final"), "small", "abs_s"),
                  "big": _layer(tr.get("diag_final"), "big", "abs_s")},
        "backward_gain_product": None if not tr.get("diag_final") else tr["diag_final"].get("backward_gain_product"),
        "delta_small_over_outlet": None if not tr.get("diag_final") else tr["diag_final"].get("delta_small_over_outlet"),
        "csp_energy_init": csp0,
        "csp_energy": {"mu": subspace_energy(g["W_mu"], mu_basis), "beta": subspace_energy(g["W_beta"], be_basis)},
        "W_rel": {"mu": _rel(g["W_mu"], g["W_mu0"]), "beta": _rel(g["W_beta"], g["W_beta0"])},
        "sense_rel": float(sense_norm(g) / (g["sense0_all"] + 1e-12)),
        "sense_rel_per_lake": [float(a / (b + 1e-12)) for a, b in zip(sense_now, g["sense0"])],
        "gain": _gain_summary(scales), "rms_trace_last": tr.get("rms_trace_last"),
        "e_seal": seal, "env": env_info(), "weights": str(wpath.relative_to(D.ROOT)),
        "wall_s": time.time() - t0, "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if not tr["crashed"]:
        te, te_feats = F.evaluate(g, encode_trials(g, mu_va, be_va), yva, ytr)
        tr_sc, tr_feats = F.evaluate(g, encode_trials(g, mu_tr, be_tr), ytr, ytr)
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
    log(f"DONE acc={acc} slope={rec['small_slope']} gap={rec['symmetry_gap']} "
        f"csp_mu={rec['csp_energy']['mu']:.3f} csp_be={rec['csp_energy']['beta']:.3f}")
    _ledger(rec)
    return rec


def _ledger(rec):
    path = D.ROOT / "results.tsv"
    test = rec.get("test") or {}
    status = "crash" if rec.get("crashed") else "screen"
    kappa, acc, settle = test.get("kappa", float("nan")), test.get("acc", float("nan")), test.get("settle_rate", float("nan"))
    row = (f"{rec.get('env', {}).get('commit', 'unknown')}\tM28H\t{rec['arm']}\t"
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


def valid_score(rec):
    if rec is None or rec.get("crashed") or not rec.get("certified_end"):
        return False
    if not rec.get("cert_init", {}).get("certified"):
        return False
    if rec.get("symmetry_gap") != 0.0:
        return False
    slope = rec.get("small_slope")
    if slope is None or not (float(slope) > SLOPE_MIN):
        return False
    test = rec.get("test") or {}
    if test.get("settle_rate", 0) < 0.98:
        return False
    updates = max(int(rec.get("train", {}).get("updates", 1)), 1)
    if rec.get("train", {}).get("refused", 0) / updates > 0.02:
        return False
    return True


def screen_decision():
    report = {"baseline": BASELINE, "line": PROMOTE_AT, "promote": [], "arms": {}}
    for arm in ARMS:
        accs, details, ready = [], [], True
        for subject in D.SCREEN:
            rec, _kind = _receipt(arm, subject, 0)
            if not valid_score(rec):
                ready = False
                details.append({"subject": subject, "missing": rec is None,
                                "crashed": bool(rec and rec.get("crashed")),
                                "acc": None if not rec or "test" not in rec else rec["test"].get("acc"),
                                "slope": None if not rec else rec.get("small_slope"),
                                "symmetry_gap": None if not rec else rec.get("symmetry_gap"),
                                "certified_end": None if not rec else rec.get("certified_end")})
                break
            accs.append(rec["test"]["acc"])
            details.append({"subject": subject, "acc": rec["test"]["acc"], "kappa": rec["test"]["kappa"],
                            "slope": rec["small_slope"], "symmetry_gap": rec["symmetry_gap"],
                            "csp": rec.get("csp_energy"), "W_rel": rec.get("W_rel"),
                            "big_lda": rec["probes"]["big"]["acc_val"]})
        if not ready:
            report["arms"][arm] = {"ready": False, "promote": False, "details": details}
            continue
        mean = float(np.mean(accs))
        promote = bool(mean >= PROMOTE_AT - 1e-15)
        report["arms"][arm] = {"ready": True, "mean": mean, "acc": accs, "margin": mean - BASELINE,
                               "promote": promote, "details": details}
        if promote:
            report["promote"].append(arm)
    return report


def _nine(arm, seed):
    accs = []
    for subject in range(1, 10):
        rec, _kind = _receipt(arm, subject, seed)
        if not valid_score(rec):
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
        base = np.asarray(LOGPOWER[seed], float)
        cvec = np.asarray([D.C_U500[i] for i in range(1, 10)] if seed == 0 else C_SEED[seed], float)
        out["seeds"][str(seed)] = {"ready": True, "acc": got.tolist(), "mean": float(got.mean()),
                                   "versus_logpower": _pack_diff(got - base), "versus_c": _pack_diff(got - cvec)}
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
