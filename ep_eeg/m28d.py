"""M28D: per-lake sensory gain and a critical period on the M27E log-power front.

T session only. The clamped drive is still mu/beta log-power with the training-set
standardization of bsl_carry_logpower_mubeta. A shared 22 by 22 spatial filter
starts at the average reference and is learned for 500 updates. Then W and the
sensory synapses freeze, and the big lake, bridges, and readout keep learning
through update 1500. The carry is the M27E fresh causal envelope.
"""
from __future__ import annotations
import argparse, hashlib, json, time

import numpy as np

from cadence.learning import LearningPhaseError

from . import m20d as D
from . import m21e as E
from . import m22e as F
from . import m26e as L
from .m16_spatial import broadband_csp
from .m18_fix import MOMENTUM, TARGET_REL, pathway_scale
from .m18_synth import subspace_energy

ROOT = D.ROOT
OUT = ROOT / "receipts" / "M28D"
M27E_SCREEN = 0.6736111111111112
ACC_PROMOTE = M27E_SCREEN + 0.015
SLOPE_CHECK = 0.05
OUTLET_FACTOR = 4.0
FREEZE_AT = 500
U_ARM = 1500
CRASH_S = 8.0
CSP_K = 4
SPECS = {
    "m27e_per_lake_gain_critical_period_u1500": {"outlet": False},
    "m27e_per_lake_gain_critical_period_out4x_u1500": {"outlet": True},
}
ARMS = tuple(SPECS)
_READ = D.PATHS["read"]
_KEEP = (D.PATHS["bridge"], D.PATHS["local_b"], D.PATHS["read"])


def promotes(mean_acc, certified=True, crashed=False, slopes=None, symmetry=None):
    slope_ok = bool(slopes) and all(s is not None and float(s) > SLOPE_CHECK for s in slopes)
    sym_ok = bool(symmetry) and all(s == 0.0 for s in symmetry)
    return bool(mean_acc >= ACC_PROMOTE - 1e-12 and certified and not crashed and slope_ok and sym_ok)


def car_matrix():
    """Gain-1 average reference. At this W the log-power matches M27E."""
    n = D.NL
    return np.eye(n) - np.ones((n, n)) / n


def logpower_and_jac(W, x, std):
    """Log-power of W x and the Jacobian of the standardized feature.

    x is (batch, time, lead). std is (lead,). The mean of the standardization
    does not enter the Jacobian.
    """
    v = np.einsum("cj,btj->btc", W, x)
    power = np.mean(v * v, axis=1)
    raw = np.log(L.EPS + power)
    scale = (1.0 / (L.EPS + power)) / np.asarray(std, float)[None, :]
    vx = np.einsum("btc,btj->bcj", v, x) * (2.0 / x.shape[1])
    return raw, scale[:, :, None] * vx


def features_of(g, x_mu, x_beta):
    raw_m, jac_m = logpower_and_jac(g["W"], x_mu, g["std"][:D.NL])
    raw_b, jac_b = logpower_and_jac(g["W"], x_beta, g["std"][D.NL:])
    s_m = (raw_m - g["mean"][:D.NL]) / g["std"][:D.NL]
    s_b = (raw_b - g["mean"][D.NL:]) / g["std"][D.NL:]
    return np.concatenate([s_m, s_b], 1), jac_m, jac_b


def _flat_bands(mu, beta):
    if mu.ndim == 4:
        mu = mu.reshape(-1, mu.shape[-2], mu.shape[-1])
        beta = beta.reshape(-1, beta.shape[-2], beta.shape[-1])
    return mu, beta


def raw_logpower(W, mu, beta):
    """Unstandardized log-power, mu channels then beta channels."""
    mu, beta = _flat_bands(mu, beta)

    def one(x):
        v = np.einsum("cj,btj->btc", W, x)
        return np.log(L.EPS + np.mean(v * v, axis=1))

    return np.concatenate([one(mu), one(beta)], 1)


def flat_features(g, mu, beta):
    """mu, beta are (trials, 11, time, 22) or already flat (rows, time, 22)."""
    mu, beta = _flat_bands(mu, beta)
    return features_of(g, mu, beta)[0]


def front_direction(g, jac_m, jac_b, free, nudged, opposite):
    beta = float(g["lr"].config.beta)
    ds = (np.asarray(nudged.state.activation) - np.asarray(opposite.state.activation)) / (2.0 * beta)
    eff = np.asarray(g["lr"].brain.efficacy, float)
    sense = g["path"] == D.PATHS["sense"]
    wrow = np.zeros((g["n"], g["ns"]))
    wrow[g["post"][sense], g["pre"][sense]] = eff[sense]
    dp = ds @ wrow
    n = D.NL
    grad = (np.einsum("bc,bcj->cj", dp[:, :n], jac_m) + np.einsum("bc,bcj->cj", dp[:, n:], jac_b))
    return grad / len(dp)


def rms_mom_step(delta, W, velocity, eta=D.ETA):
    rms = float(np.sqrt(np.mean(delta ** 2)))
    unit = delta / (rms + 1e-12)
    rel = np.abs(eta * unit) / (np.abs(W) + 1e-8)
    scale = pathway_scale(float(np.median(rel)), target=TARGET_REL)
    step = eta * unit * scale
    vel = MOMENTUM * velocity + (1.0 - MOMENTUM) * step
    return W + vel, vel


def _sense_mask(g, neurons):
    sense = g["path"] == D.PATHS["sense"]
    return sense & np.isin(g["post"], np.asarray(neurons, int).ravel())


def _neuron_rms(eff, g, p, neurons):
    out = []
    for neuron in np.asarray(neurons, int).ravel():
        m = _sense_mask(g, [int(neuron)])
        drive = p[:, g["pre"][m]] @ eff[m]
        out.append(float(np.sqrt(np.mean(drive ** 2))))
    return out


def adapt_sense(g, p, target=1.0):
    """One positive scalar per small lake. W is not touched."""
    eff = np.asarray(g["lr"].brain.efficacy, float).copy()
    scales = []
    for row in g["small"]:
        med = float(np.median(_neuron_rms(eff, g, p, row)))
        scale = 1.0 if med <= 1e-18 else float(target / med)
        eff = np.where(_sense_mask(g, row), eff * scale, eff)
        scales.append(scale)
    g["lr"].brain = g["lr"].brain.with_parameters(
        efficacy=eff, bias=np.asarray(g["lr"].brain.bias, float))
    per = [float(np.median(_neuron_rms(eff, g, p, row))) for row in g["small"]]
    return {"scales": scales, "rms_per_lake": per}


def scale_outlet(edges, neurons, path, out, factor):
    e = np.array(edges, float, copy=True)
    b = np.array(neurons, float, copy=True)
    if factor != 1.0:
        e[np.asarray(path) == _READ] *= factor
        b[np.asarray(out, int)] *= factor
    return e, b


def critical_delta(edges, neurons, path, out):
    e = np.where(np.isin(np.asarray(path), _KEEP), np.array(edges, float, copy=True), 0.0)
    b = np.zeros(len(neurons), float)
    idx = np.asarray(out, int)
    b[idx] = np.asarray(neurons, float)[idx]
    return e, b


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


def _drive(g, sources, h):
    drive = D.drive_of(g, sources)
    if g["alpha"] != 0.0 and h is not None:
        drive[:, g["big"].ravel()] += float(g["alpha"]) * h
    return drive


def _restore_frozen(g):
    eff = np.asarray(g["lr"].brain.efficacy, float).copy()
    mask = g["sense_mask"]
    drift = float(np.max(np.abs(eff[mask] - g["sense_frozen"][mask])))
    eff[mask] = g["sense_frozen"][mask]
    g["lr"].brain = g["lr"].brain.with_parameters(
        efficacy=eff, bias=np.asarray(g["lr"].brain.bias, float))
    g["W"] = np.array(g["W_frozen"], float, copy=True)
    return drift


def _freeze(g):
    g["W_frozen"] = np.array(g["W"], float, copy=True)
    g["sense_frozen"] = np.array(g["lr"].brain.efficacy, float, copy=True)
    g["sense_mask"] = g["path"] == D.PATHS["sense"]
    local = g["path"] == D.PATHS["local_s"]
    g["local_s_frozen"] = np.array(g["sense_frozen"][local], float, copy=True)
    g["local_s_mask"] = local


def _apply_contrast(g, edges, neurons):
    g["lr"].apply(float(g["lr"].config.eta) * np.asarray(edges, float),
                  float(g["lr"].config.eta_bias) * np.asarray(neurons, float))


def one_update(g, x_mu, x_beta, y, h, phase2, outlet_factor):
    src, jac_m, jac_b = features_of(g, x_mu, x_beta)
    free, nudged, opposite = _phases(g, _drive(g, src, h), y)
    edges, neurons = g["lr"].contrast(free.state, nudged.state, opposite.state)
    if phase2:
        edges, neurons = critical_delta(edges, neurons, g["path"], g["out"])
        edges, neurons = scale_outlet(edges, neurons, g["path"], g["out"], outlet_factor)
        _apply_contrast(g, edges, neurons)
        return {"scales": None}
    w_before = np.array(g["lr"].brain.efficacy, float)
    _apply_contrast(g, edges, neurons)
    eff_now = np.array(g["lr"].brain.efficacy, float)
    bias_now = np.array(g["lr"].brain.bias, float)
    g["lr"].brain = g["lr"].brain.with_parameters(efficacy=w_before, bias=bias_now)
    delta = front_direction(g, jac_m, jac_b, free, nudged, opposite)
    g["lr"].brain = g["lr"].brain.with_parameters(efficacy=eff_now, bias=bias_now)
    g["W"], g["velocity"] = rms_mom_step(delta, g["W"], g["velocity"])
    src2 = features_of(g, x_mu, x_beta)[0]
    return adapt_sense(g, src2, 1.0)


def _rows(windows, indices):
    flat = windows.reshape(-1, windows.shape[-2], windows.shape[-1])
    return flat[np.asarray(indices, int)]


def _csp(seg, y, W):
    filters = broadband_csp(np.asarray(seg), np.asarray(y))
    basis = np.asarray(filters[:CSP_K], float).T
    return subspace_energy(W, basis)


def _band_windows(seg):
    from eval.preprocess import subwindows
    out = {}
    for name, band in (("mu", L.MU_BAND), ("beta", L.BETA_BAND)):
        sw = subwindows(D.bandpass(seg, band[0], band[1]))
        out[name] = np.ascontiguousarray(np.transpose(sw, (0, 1, 3, 2)))
    return out


def _local_s_rel(g):
    if "local_s_frozen" not in g:
        return None
    now = np.asarray(g["lr"].brain.efficacy, float)[g["local_s_mask"]]
    base = g["local_s_frozen"]
    return float(np.linalg.norm(now - base) / (np.linalg.norm(base) + 1e-12))


def _front_rel(g):
    return float(np.linalg.norm(g["W"] - g["W0"]) / (np.linalg.norm(g["W0"]) + 1e-12))


def train(g, mu, beta, y, subject, U, outlet, log=print, checkpoint=None, freeze_at=None,
         checkpoint_at=(500, 1000, 1500)):
    rng = np.random.default_rng(24000 + 100 * int(subject) + int(g["seed"]))
    n_rows = mu.shape[0] * mu.shape[1]
    nb = max(1, n_rows // D.BATCH)
    refused = projected = refreshes = refresh_failures = 0
    scales, drifts, marks = [], [], []
    slow = []
    t0 = time.time()
    y_flat = np.repeat(np.asarray(y, int), mu.shape[1])
    take = np.random.default_rng(17017 + int(subject)).choice(n_rows, size=min(32, n_rows), replace=False)
    src0 = flat_features(g, mu, beta)
    diag0 = D.diagnose(g, src0[take], y_flat[take])
    cache = np.zeros((n_rows, len(g["big"].ravel())))
    freeze_at = FREEZE_AT if freeze_at is None else int(freeze_at)
    checkpoint_at = {int(v) for v in checkpoint_at}
    for u in range(U):
        phase2 = u >= freeze_at
        if u % nb == 0:
            feat = flat_features(g, mu, beta)
            fresh = F.refresh_cache(g, feat)
            refreshes += 1
            if fresh is None:
                refresh_failures += 1
            else:
                cache = fresh
            perm = rng.permutation(n_rows)
        sl = perm[(u % nb) * D.BATCH:(u % nb + 1) * D.BATCH]
        ts = time.time()
        try:
            h = E._cache_previous(cache, sl)
            info = one_update(g, _rows(mu, sl), _rows(beta, sl), y_flat[sl], h, phase2,
                              OUTLET_FACTOR if outlet and phase2 else 1.0)
            if D.project(g):
                projected += 1
            if phase2:
                drifts.append(_restore_frozen(g))
            elif info["scales"] is not None:
                scales.append(info["scales"])
        except LearningPhaseError:
            refused += 1
            if D.project(g):
                projected += 1
            if phase2 and "sense_frozen" in g:
                _restore_frozen(g)
        slow.append(time.time() - ts)
        if u + 1 == freeze_at and "W_frozen" not in g:
            _freeze(g)
        if u + 1 == 20:
            med = float(np.median(slow))
            if med > CRASH_S or refused > 10:
                log(f"crash-stop u=20 median_step={med:.3f}s refused={refused}")
                break
        if checkpoint is not None and (u + 1) in checkpoint_at and len(slow) == u + 1:
            marks.append(checkpoint(u + 1))
            log(f"checkpoint u={u + 1} acc={marks[-1].get('acc')}")
        if (u + 1) % 250 == 0 or u + 1 == U:
            log(f"u={u + 1} refused={refused} refresh_fail={refresh_failures} "
                f"med_step={float(np.median(slow)):.3f}s Wrel={_front_rel(g):.3f} t={time.time() - t0:.0f}")
    src1 = flat_features(g, mu, beta)
    diag1 = D.diagnose(g, src1[take], y_flat[take]) if slow and len(slow) == U else None
    slope = None if not diag1 else diag1["layers"]["small"]["abs_slope"]
    rel_frozen = None
    if "W_frozen" in g:
        rel_frozen = float(np.linalg.norm(g["W"] - g["W_frozen"]) / (np.linalg.norm(g["W_frozen"]) + 1e-12))
    return {
        "updates": 0 if not slow else int(len(slow)), "refused": refused, "projections": projected,
        "refreshes": refreshes, "refresh_failures": refresh_failures,
        "wall_s": time.time() - t0, "median_step_s": float(np.median(slow)) if slow else None,
        "crashed": bool(not slow or len(slow) < U),
        "diag_init": diag0, "diag_final": diag1, "small_slope": slope,
        "slope_above_0.05": bool(slope is not None and slope > SLOPE_CHECK),
        "gain_scales": scales, "checkpoints": marks,
        "sense_restore_max": None if not drifts else float(np.max(drifts)),
        "front_rel_after_freeze": rel_frozen, "local_s_rel_after_freeze": _local_s_rel(g),
        "certified_end": bool(E.certificate_now(g).get("certified")),
    }


def _gain_summary(scales):
    if not scales:
        return None
    arr = np.asarray(scales, float)
    return {
        "n": int(arr.shape[0]),
        "median": [float(v) for v in np.median(arr, axis=0)],
        "cum_end": [float(v) for v in np.cumprod(arr, axis=0)[-1]],
    }


def _existing(arm, subject, seed):
    for folder in ("screen", "confirm"):
        path = OUT / folder / f"{arm}_A{subject:02d}_s{seed}_U{U_ARM}.json"
        if path.is_file():
            return path
    return None


def run_job(subject, arm, seed, log=print):
    spec = SPECS[arm]
    t0 = time.time()
    seal = D.seal_or_stop()
    data = D.load_t(subject)
    g = L.build_mubeta(21000 + 100 * int(subject) + int(seed), eta=D.ETA)
    g["leak"] = np.ones(g["n"], float)
    g["alpha"] = F.ALPHA_HALF
    g["seed"] = int(seed)
    g["arm"] = arm
    g["W"] = car_matrix()
    g["W0"] = np.array(g["W"], float, copy=True)
    g["velocity"] = np.zeros_like(g["W"])
    tr_w = _band_windows(data["train"]["seg"])
    va_w = _band_windows(data["val"]["seg"])
    raw = raw_logpower(g["W"], tr_w["mu"], tr_w["beta"])
    g["mean"] = raw.mean(axis=0)
    g["std"] = raw.std(axis=0)
    g["std"] = np.where(g["std"] < 1e-12, 1.0, g["std"])
    feat_tr = (raw - g["mean"]) / g["std"]
    sense = D.condition_sensory(g, feat_tr)
    cert0 = E.certificate_now(g)
    if not cert0.get("certified"):
        raise RuntimeError(f"init certificate failed: {cert0}")
    y = {"train": np.asarray(data["train"]["y"], int), "val": np.asarray(data["val"]["y"], int)}
    csp0 = _csp(data["train"]["seg"], y["train"], g["W0"])

    def _eval_sources(split_w):
        return flat_features(g, split_w["mu"], split_w["beta"]).reshape(
            len(split_w["mu"]), D.M.N_SUB, g["ns"])

    def checkpoint(u, g=g):
        te, te_feats, _, _ = E.evaluate_ordered(g, _eval_sources(va_w), y["val"], y["train"])
        tr_sc, tr_feats, _, _ = E.evaluate_ordered(g, _eval_sources(tr_w), y["train"], y["train"])
        te.pop("pred", None)
        tr_sc.pop("pred", None)
        probed = D.probes(tr_feats, y["train"], te_feats, y["val"])
        return {
            "u": int(u), "acc": te["acc"], "kappa": te["kappa"], "settle_rate": te["settle_rate"],
            "confusion": te["confusion"], "margin_mean": te["margin_mean"],
            "front_rel": _front_rel(g),
            "source": probed["source"]["acc_val"], "small": probed["small"]["acc_val"],
            "big": probed["big"]["acc_val"],
        }

    tr = train(g, tr_w["mu"], tr_w["beta"], y["train"], subject, U_ARM, spec["outlet"], log=log,
               checkpoint=checkpoint)
    te_src = _eval_sources(va_w)
    tr_src = _eval_sources(tr_w)
    te, te_feats = F.evaluate(g, te_src, y["val"], y["train"])
    tr_sc, tr_feats = F.evaluate(g, tr_src, y["train"], y["train"])
    pred = te.pop("pred")
    tr_sc.pop("pred", None)
    probed = D.probes(tr_feats, y["train"], te_feats, y["val"])
    wpath = OUT / "weights" / f"{arm}_A{subject:02d}_s{seed}_U{U_ARM}.npz"
    wpath.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(wpath, eff=np.asarray(g["lr"].brain.efficacy, float),
                        bias=np.asarray(g["lr"].brain.bias, float), W=np.array(g["W"]), W0=g["W0"])
    from ep_eeg.m13_common import env_info, write_receipt
    scales = tr.pop("gain_scales")
    sym = E.symmetry_gap(g)
    rec = {
        "stage": "M28D", "split": "val", "subject": int(subject), "arm": arm, "seed": int(seed),
        "U": U_ARM, "eta": D.ETA, "alpha": float(g["alpha"]), "rms_target": 1.0,
        "outlet_factor_phase2": OUTLET_FACTOR if spec["outlet"] else 1.0, "freeze_at": FREEZE_AT,
        "cert_init": cert0, "sense_condition": sense, "train": tr, "test": te, "train_score": tr_sc,
        "probes": probed, "pred": pred, "y": y["val"].tolist(),
        "gap_big_minus_argmax": float(probed["big"]["acc_val"] - te["acc"]),
        "csp_energy_init": csp0, "csp_energy": _csp(data["train"]["seg"], y["train"], g["W"]),
        "front_rel": _front_rel(g), "gain": _gain_summary(scales),
        "small_slope": tr.get("small_slope"), "symmetry_gap": sym,
        "data_sha256": hashlib.sha256(np.ascontiguousarray(feat_tr).tobytes()
                                      + np.ascontiguousarray(flat_features(g, va_w["mu"], va_w["beta"])).tobytes()
                                      ).hexdigest(),
        "e_seal": seal, "env": env_info(), "weights": str(wpath.relative_to(ROOT)),
        "wall_s": time.time() - t0, "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    folder = "screen" if int(subject) in D.SCREEN and int(seed) == 0 else "confirm"
    write_receipt(OUT / folder / f"{arm}_A{subject:02d}_s{seed}_U{U_ARM}.json", rec)
    log(f"DONE acc={te['acc']:.4f} k={te['kappa']:.4f} slope={tr.get('small_slope')} "
        f"sym={sym} csp={rec['csp_energy']:.3f} bigLDA={probed['big']['acc_val']:.4f}")
    return rec


def screen_rows():
    rows = {}
    for arm in ARMS:
        acc, certs, crashes, slopes, syms, missing = [], [], [], [], [], []
        for s in D.SCREEN:
            path = _existing(arm, s, 0)
            if path is None:
                missing.append(s)
                continue
            rec = json.loads(path.read_text())
            acc.append(rec["test"]["acc"])
            certs.append(bool(rec["train"]["certified_end"]) and bool(rec["cert_init"]["certified"]))
            crashes.append(bool(rec["train"]["crashed"]))
            slopes.append(rec.get("small_slope"))
            syms.append(rec.get("symmetry_gap"))
        if missing:
            rows[arm] = {"missing": missing}
            continue
        mean = float(np.mean(acc))
        ok = all(certs) and not any(crashes)
        rows[arm] = {
            "acc": acc, "mean": mean, "slopes": slopes, "symmetry": syms, "certified": ok,
            "promote": promotes(mean, ok, False, slopes, syms),
        }
    return rows


def _run_missing(arm, subjects, seeds):
    for seed in seeds:
        for subject in subjects:
            if _existing(arm, subject, seed):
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
