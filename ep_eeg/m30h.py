"""M30H: Riemannian tangent steps on the row spheres of the spatial filters.

T session only. The Euclidean gradient of each row loses its radial part.
One positive scalar per filter makes the median row angle exactly theta,
then every row is retracted to its average-reference length. Arm 1 is the
M26E two-band front at 3e-3 rad/step. Arm 2 is the M28E four-band front at
1e-3 rad/step. There is no momentum.
"""
from __future__ import annotations
import argparse, fcntl, hashlib, json, os, time, warnings

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("MNE_DATA", "/workspace/mne_data")

import numpy as np
import cadence as cd
from cadence.learning import Learner, LearnerConfig, LearningPhaseError, evenodd_neuron_model

from . import m20d as D
from . import m21e as E
from . import m22e as F
from . import m28h as H
from .m18_synth import subspace_energy
from .m24e import C_SEED
from .m29h import project_rows

ARM_2 = "m30h_riemannian_w_m26e_u500"
ARM_4 = "m30h_riemannian_w_m28e_4band_u1500"
ARMS = (ARM_2, ARM_4)
BANDS2 = (H.MU_BAND, H.BETA_BAND)
# Published M28E bank. Mu ends at 12 Hz, the same edge as M26E.
BANDS4 = ((4.0, 8.0), (8.0, 12.0), (13.0, 20.0), (20.0, 30.0))
NAMES2 = ("mu", "beta")
NAMES4 = ("theta", "mu", "low_beta", "high_beta")
THETA = {ARM_2: 3e-3, ARM_4: 1e-3}
BARS = {
    ARM_2: {"baseline": 0.6284722222222222, "line": 0.6534722222222222},
    ARM_4: {"baseline": 0.701388888888889, "line": 0.701388888888889 + 0.015},
}
M28E = {
    0: [0.6458333333333334, 0.4270833333333333, 0.7083333333333334, 0.5208333333333334,
        0.3854166666666667, 0.3854166666666667, 0.7708333333333334, 0.75, 0.71875],
    1: [0.6041666666666666, 0.4791666666666667, 0.6875, 0.3854166666666667,
        0.3854166666666667, 0.3958333333333333, 0.75, 0.7604166666666666, 0.7083333333333334],
    2: [0.6770833333333334, 0.3854166666666667, 0.7291666666666666, 0.4479166666666667,
        0.375, 0.3854166666666667, 0.7708333333333334, 0.7604166666666666, 0.7291666666666666],
}
ABS_S_MAX = 2.0
NORM_TOL = 1e-8
SAMPLE_AT = (250, 500, 750, 1000, 1250, 1500)
CKPT_AT = (500, 1000)
OUT = D.ROOT / "receipts" / "M30H"


def u_of(arm):
    if arm == ARM_2:
        return 500
    if arm == ARM_4:
        return 1500
    raise ValueError(arm)


def bands_of(arm):
    return BANDS2 if arm == ARM_2 else BANDS4


def names_of(arm):
    return NAMES2 if arm == ARM_2 else NAMES4


def tangent_rows(G, W):
    """g_tan = g - ((g · w) / ||w||^2) w, one row at a time."""
    G = np.asarray(G, float)
    W = np.asarray(W, float)
    dots = np.sum(G * W, axis=1)
    n2 = np.sum(W * W, axis=1)
    coef = np.zeros(len(W))
    live = n2 > 1e-18
    coef[live] = dots[live] / n2[live]
    return G - coef[:, None] * W


def tangent_step(G, W, theta):
    """Scale the tangent so the median row angle equals theta. Returns step, scalar, median angle."""
    Gt = tangent_rows(G, W)
    wn = np.linalg.norm(W, axis=1)
    gn = np.linalg.norm(Gt, axis=1)
    a = np.zeros(len(W))
    live = wn > 1e-18
    a[live] = gn[live] / np.maximum(wn[live], 1e-18)
    med = float(np.median(a))
    if med <= 1e-18:
        return np.zeros_like(Gt), 0.0, 0.0
    scale = float(np.tan(theta) / med)
    step = scale * Gt
    ang = np.arctan2(np.linalg.norm(step, axis=1), np.maximum(wn, 1e-18))
    ang = np.where(live, ang, 0.0)
    return step, scale, float(np.median(ang))


def logpower_raw(seg, bands):
    """(n, 22, 750) -> (n, 11, 22 * n_bands). CAR then log power, not yet standardized."""
    from eval.preprocess import subwindows
    seg = np.asarray(seg, np.float64)
    parts = []
    for lo, hi in bands:
        sw = subwindows(D.bandpass(seg, lo, hi))
        car = sw - sw.mean(axis=2, keepdims=True)
        parts.append(np.log(H.EPS + np.mean(car * car, axis=-1)))
    return np.ascontiguousarray(np.concatenate(parts, axis=-1))


def band_windows(seg, bands):
    from eval.preprocess import subwindows
    seg = np.asarray(seg, np.float64)
    out = []
    for lo, hi in bands:
        sw = subwindows(D.bandpass(seg, lo, hi))
        if sw.shape[-1] != 125 or sw.shape[-2] != D.NL:
            raise RuntimeError(f"unexpected subwindow shape {sw.shape}")
        out.append(np.ascontiguousarray(np.transpose(sw, (0, 1, 3, 2))))
    return out


def encode_bands(Ws, xs, mean, std):
    zs, jacs = [], []
    for b, (W, x) in enumerate(zip(Ws, xs)):
        sl = slice(b * D.NL, (b + 1) * D.NL)
        z, jac = H._log_jac(W, x, mean[sl], std[sl])
        zs.append(z)
        jacs.append(jac)
    return np.concatenate(zs, axis=1), jacs


def encode_trials(g, windows):
    flat = [H.flatten_windows(x) for x in windows]
    z, _ = encode_bands(g["Ws"], flat, g["mean"], g["std"])
    return z.reshape(windows[0].shape[0], windows[0].shape[1], g["ns"])


def build_bands(init_seed, n_bands, eta=D.ETA):
    """Free synapses copied from spatial_hier. Each band gets a copy of the sensory map."""
    if n_bands < 1:
        raise ValueError(n_bands)
    src = D.build("spatial_hier", init_seed, eta=eta)
    shift = D.NL * (n_bands - 1)
    ns = D.NL * n_bands
    pre, post = src["pre"], src["post"]
    eff = np.asarray(src["lr"].brain.efficacy, float)
    path = src["path"]
    sense = path == D.PATHS["sense"]
    pieces_pre = [pre[~sense] + shift]
    pieces_post = [post[~sense] + shift]
    pieces_eff = [eff[~sense]]
    pieces_path = [path[~sense]]
    for b in range(n_bands):
        pieces_pre.append(pre[sense] + b * D.NL)
        pieces_post.append(post[sense] + shift)
        pieces_eff.append(eff[sense])
        pieces_path.append(path[sense])
    pre_n = np.concatenate(pieces_pre)
    post_n = np.concatenate(pieces_post)
    eff_n = np.concatenate(pieces_eff)
    path_n = np.concatenate(pieces_path)
    small, big, out, n = D.layout(ns)
    if not np.array_equal(small, src["small"] + shift):
        raise RuntimeError("lake indices did not shift by the extra sources")
    conn = cd.Connectome.from_synapses(n, pre=pre_n, post=post_n)
    order = np.lexsort((pre_n, post_n))
    if not (np.array_equal(conn.pre, pre_n[order]) and np.array_equal(conn.post, post_n[order])):
        raise RuntimeError("synapse order does not match the connectome")
    eff_n, path_n = eff_n[order], path_n[order]
    pre_n, post_n = conn.pre, conn.post
    model = evenodd_neuron_model(np.ones(n), np.zeros(n), linear=range(ns), dt=0.5)
    lip = model.lipschitz_per_neuron(n)
    brain = cd.NeuralGraph(conn, model, efficacy=eff_n, bias=np.zeros(n), dense_limit=256)
    lc = LearnerConfig(
        beta=D.BETA, eta=eta, eta_bias=eta / 10, centered=True,
        free_steps=D.FREE_STEPS, nudged_steps=D.FREE_STEPS, tolerance=D.TOL,
        nudge="cross_entropy", temperature=D.TEMP, normalize=0.0, normalize_floor=1e-3,
        momentum=0.0, decay=0.0, scale_cap=1e9, qualified=True, damping=3, surprise=False,
    )
    pn = np.zeros(n, bool)
    pn[ns:] = True
    pl = np.ones(conn.synapses, bool)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lr = Learner(brain, list(out), config=lc, plastic_synapses=pl, plastic_neurons=pn, reciprocal=True)
    return {
        "lr": lr, "conn": conn, "model": model, "lip": lip, "pre": pre_n, "post": post_n,
        "path": path_n, "ff": (pre_n >= ns) & (post_n >= ns), "ns": ns, "n": n,
        "small": small, "big": big, "out": out,
        "owners": np.concatenate([D.lake_of_channel() for _ in range(n_bands)]),
        "eta": float(eta), "pl": pl,
    }


def prepare(subject, seed, arm):
    bands = bands_of(arm)
    g = build_bands(21000 + 100 * int(subject) + int(seed), len(bands))
    g["leak"] = np.ones(g["n"], float)
    g["alpha"] = F.ALPHA_HALF
    g["seed"] = int(seed)
    g["theta"] = float(THETA[arm])
    g["arm_m30"] = arm
    W0 = H.car_matrix()
    g["Ws"] = [W0.copy() for _ in bands]
    g["W0s"] = [W0.copy() for _ in bands]
    g["row_norms"] = [np.linalg.norm(W, axis=1).copy() for W in g["W0s"]]
    g["restored_rows"] = 0
    return g


def front_deltas_bands(g, jacs, nudged, opposite):
    beta = float(g["lr"].config.beta)
    ds = (np.asarray(nudged.state.activation) - np.asarray(opposite.state.activation)) / (2.0 * beta)
    eff = np.asarray(g["lr"].brain.efficacy, float)
    sense = g["path"] == D.PATHS["sense"]
    wrow = np.zeros((g["n"], g["ns"]))
    wrow[g["post"][sense], g["pre"][sense]] = eff[sense]
    dp = ds @ wrow
    n = len(dp)
    out = []
    for b, jac in enumerate(jacs):
        sl = slice(b * D.NL, (b + 1) * D.NL)
        out.append(np.einsum("bc,bcj->cj", dp[:, sl], jac) / n)
    return out


def one_update(g, xs, y, h):
    z, jacs = encode_bands(g["Ws"], xs, g["mean"], g["std"])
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
    deltas = front_deltas_bands(g, jacs, nudged, opposite)
    g["lr"].brain = g["lr"].brain.with_parameters(efficacy=eff_now, bias=bias_now)
    angles = []
    new_ws = []
    for b, delta in enumerate(deltas):
        step, _scale, ang = tangent_step(delta, g["Ws"][b], g["theta"])
        updated, nrest = project_rows(g["Ws"][b] + step, g["row_norms"][b], g["W0s"][b])
        g["restored_rows"] += nrest
        new_ws.append(updated)
        angles.append(ang)
    g["Ws"] = new_ws
    z2, _ = encode_bands(g["Ws"], xs, g["mean"], g["std"])
    info = H.adapt_sense(g, z2, H.RMS_TARGET)
    info["angles"] = angles
    return info


def _angles(g):
    from .m29h import row_angles
    return {name: row_angles(W, W0) for name, W, W0 in zip(names_of(g["arm_m30"]), g["Ws"], g["W0s"])}


def _norm_errors(g):
    return {name: float(np.max(np.abs(np.linalg.norm(W, axis=1) - target)))
            for name, W, target in zip(names_of(g["arm_m30"]), g["Ws"], g["row_norms"])}


def _sample(g, xs, y, take, u):
    flat = [x[take] for x in xs]
    z, _ = encode_bands(g["Ws"], flat, g["mean"], g["std"])
    diag = D.diagnose(g, z, y[take])
    return {
        "u": int(u),
        "source_abs_s": H._layer(diag, "source", "abs_s"),
        "small_slope": H._layer(diag, "small", "abs_slope"),
        "angle": _angles(g),
        "norm_error": _norm_errors(g),
    }


def train(g, xs, y, subject, U, log=print, checkpoint=None):
    rng = np.random.default_rng(24000 + 100 * int(subject) + int(g["seed"]))
    n = len(y)
    nb = max(1, n // D.BATCH)
    refused = projected = refreshes = refresh_failures = 0
    scales, rms_trace, slow, trace, step_angles = [], [], [], [], []
    cache = np.zeros((n, len(g["big"].ravel())))
    t0 = time.time()
    take = np.random.default_rng(17017 + int(subject)).choice(n, size=min(32, n), replace=False)
    try:
        diag0 = D.diagnose(g, encode_bands(g["Ws"], [x[take] for x in xs], g["mean"], g["std"])[0], y[take])
    except Exception as exc:
        diag0 = {"error": str(exc)}
    for u in range(U):
        if u % nb == 0:
            z_all, _ = encode_bands(g["Ws"], xs, g["mean"], g["std"])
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
            z_now, _ = encode_bands(g["Ws"], [x[sl] for x in xs], g["mean"], g["std"])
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
        want_sample = (u + 1) in SAMPLE_AT
        want_ckpt = checkpoint is not None and (u + 1) in CKPT_AT and (u + 1) < U
        if want_sample or want_ckpt:
            try:
                snap = _sample(g, xs, y, take, u + 1)
            except Exception as exc:
                snap = {"u": int(u + 1), "error": str(exc), "source_abs_s": None}
            if want_sample:
                trace.append(snap)
            if want_ckpt:
                checkpoint(u + 1, snap)
        if (u + 1) % 250 == 0 or u + 1 == U:
            sabs = None if snap is None else snap.get("source_abs_s")
            log(f"u={u + 1} refused={refused} med_step={float(np.median(slow)):.3f}s |s|={sabs} t={time.time() - t0:.0f}")
    diag1 = None
    if slow and len(slow) == U:
        try:
            diag1 = D.diagnose(g, encode_bands(g["Ws"], [x[take] for x in xs], g["mean"], g["std"])[0], y[take])
        except Exception as exc:
            diag1 = {"error": str(exc)}
    slope = None if not diag1 or "layers" not in diag1 else diag1["layers"]["small"]["abs_slope"]
    return {
        "updates": 0 if not slow else int(len(slow)), "refused": refused, "projections": projected,
        "refreshes": refreshes, "refresh_failures": refresh_failures,
        "wall_s": time.time() - t0, "median_step_s": float(np.median(slow)) if slow else None,
        "crashed": bool(not slow or len(slow) < U),
        "diag_init": diag0, "diag_final": diag1, "small_slope": slope,
        "source_trace": trace, "gain_scales": scales, "step_angles": step_angles,
        "rms_trace_last": None if not rms_trace else rms_trace[-1],
        "restored_rows": int(g["restored_rows"]),
        "certified_end": bool(E.certificate_now(g).get("certified")),
    }


def _csp(seg, y, bands, Ws):
    out = {}
    for name, (lo, hi), W in zip(names_of_ws(bands, Ws), bands, Ws):
        basis = H._csp_basis(seg, y, lo, hi)
        out[name] = subspace_energy(W, basis)
    return out


def names_of_ws(bands, Ws):
    return NAMES4 if len(Ws) == 4 else NAMES2


def run_job(subject, arm, seed, kind, log=print):
    t0 = time.time()
    U = u_of(arm)
    bands = bands_of(arm)
    seal = D.seal_or_stop()
    data = D.load_t(subject)
    g = prepare(subject, seed, arm)
    wins_tr = band_windows(data["train"]["seg"], bands)
    wins_va = band_windows(data["val"]["seg"], bands)
    xs = [H.flatten_windows(w) for w in wins_tr]
    width = D.NL * len(bands)
    raw, _ = encode_bands(g["Ws"], xs, np.zeros(width), np.ones(width))
    mean = raw.mean(axis=0)
    std = raw.std(axis=0)
    std = np.where(std < 1e-12, 1.0, std)
    g["mean"], g["std"] = mean, std
    ztr, _ = encode_bands(g["Ws"], xs, mean, std)
    y = np.repeat(np.asarray(data["train"]["y"], int), D.M.N_SUB)
    yva = np.asarray(data["val"]["y"], int)
    ytr = np.asarray(data["train"]["y"], int)
    sense = D.condition_sensory(g, ztr)
    g["sense0_all"] = H.sense_norm(g)
    cert0 = E.certificate_now(g)
    if not cert0.get("certified"):
        raise RuntimeError(f"init certificate failed: {cert0}")
    csp0 = _csp(data["train"]["seg"], ytr, bands, g["W0s"])
    checkpoints = {}

    def on_ckpt(u, snap):
        te, te_feats = F.evaluate(g, encode_trials(g, wins_va), yva, ytr)
        tr_sc, tr_feats = F.evaluate(g, encode_trials(g, wins_tr), ytr, ytr)
        te.pop("pred", None)
        tr_sc.pop("pred", None)
        checkpoints[str(u)] = {
            "u": int(u), "test": te, "train_acc": tr_sc.get("acc"),
            "probes": D.probes(tr_feats, ytr, te_feats, yva),
            "source_abs_s": snap.get("source_abs_s"), "angle": snap.get("angle"),
            "csp_energy": _csp(data["train"]["seg"], ytr, bands, g["Ws"]),
        }
        log(f"checkpoint u={u} acc={te.get('acc')} |s|={snap.get('source_abs_s')}")

    tr = train(g, xs, y, subject, U, log=log, checkpoint=on_ckpt if arm == ARM_4 else None)
    scales = tr.pop("gain_scales")
    step_angles = tr.pop("step_angles")
    wpath = OUT / "weights" / f"{arm}_A{subject:02d}_s{seed}_U{U}.npz"
    wpath.parent.mkdir(parents=True, exist_ok=True)
    payload = {f"W{b}": W for b, W in enumerate(g["Ws"])}
    payload.update({f"W0{b}": W for b, W in enumerate(g["W0s"])})
    payload["eff"] = np.asarray(g["lr"].brain.efficacy, float)
    payload["bias"] = np.asarray(g["lr"].brain.bias, float)
    np.savez_compressed(wpath, **payload)
    from ep_eeg.m13_common import env_info, write_receipt
    ang_arr = np.asarray(step_angles, float) if step_angles else np.zeros((0, len(bands)))
    rec = {
        "stage": "M30H", "kind": kind, "arm": arm, "subject": int(subject), "seed": int(seed),
        "U": int(U), "theta": float(g["theta"]), "alpha": float(g["alpha"]), "rms_target": H.RMS_TARGET,
        "bands": [list(b) for b in bands],
        "standardize": {"mean": mean, "std": std, "eps": H.EPS},
        "cert_init": cert0, "sense_condition": sense, "train": tr,
        "crashed": bool(tr["crashed"]), "certified_end": bool(tr["certified_end"]),
        "symmetry_gap": E.symmetry_gap(g), "small_slope": tr.get("small_slope"),
        "abs_s": {"source": H._layer(tr.get("diag_final"), "source", "abs_s"),
                  "small": H._layer(tr.get("diag_final"), "small", "abs_s"),
                  "big": H._layer(tr.get("diag_final"), "big", "abs_s")},
        "source_trace": tr.get("source_trace"),
        "angle": _angles(g), "norm_error": _norm_errors(g),
        "step_angle_median": None if ang_arr.size == 0 else [float(v) for v in np.median(ang_arr, axis=0)],
        "csp_energy_init": csp0, "csp_energy": _csp(data["train"]["seg"], ytr, bands, g["Ws"]),
        "restored_rows": tr.get("restored_rows"), "checkpoints": checkpoints,
        "sense_rel": float(H.sense_norm(g) / (g["sense0_all"] + 1e-12)),
        "gain": H._gain_summary(scales), "rms_trace_last": tr.get("rms_trace_last"),
        "e_seal": seal, "env": env_info(), "weights": str(wpath.relative_to(D.ROOT)),
        "wall_s": time.time() - t0, "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if not tr["crashed"]:
        te, te_feats = F.evaluate(g, encode_trials(g, wins_va), yva, ytr)
        tr_sc, tr_feats = F.evaluate(g, encode_trials(g, wins_tr), ytr, ytr)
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
    log(f"DONE acc={acc} |s|={rec['abs_s']['source']} slope={rec['small_slope']} csp={rec['csp_energy']}")
    _ledger(rec)
    return rec


def _ledger(rec):
    path = D.ROOT / "results.tsv"
    test = rec.get("test") or {}
    status = "crash" if rec.get("crashed") else "screen"
    row = (f"{rec.get('env', {}).get('commit', 'unknown')}\tM30H\t{rec['arm']}\t"
           f"{test.get('kappa', float('nan')):.6f}\t{test.get('acc', float('nan')):.6f}\t"
           f"{test.get('settle_rate', float('nan')):.4f}\t{rec['seed']}\t{rec.get('wall_s', float('nan')):.1f}\t"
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
    if not err:
        return False
    return all(val is not None and float(val) <= NORM_TOL for val in err.values())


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
    return _norm_held(rec)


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
                    "acc": None if not rec or "test" not in rec else rec["test"].get("acc"),
                    "source_abs_s": None if not rec else (rec.get("abs_s") or {}).get("source"),
                    "slope": None if not rec else rec.get("small_slope"),
                    "symmetry_gap": None if not rec else rec.get("symmetry_gap"),
                    "certified_end": None if not rec else rec.get("certified_end"),
                })
                break
            accs.append(rec["test"]["acc"])
            details.append({"subject": subject, "acc": rec["test"]["acc"], "kappa": rec["test"]["kappa"],
                            "source_abs_s": rec["abs_s"]["source"], "angle": rec.get("angle"),
                            "csp": rec.get("csp_energy"),
                            "source_lda": rec["probes"]["source"]["acc_val"],
                            "big_lda": rec["probes"]["big"]["acc_val"]})
        if not ready:
            report["arms"][arm] = {"ready": False, "promote": False, "baseline": bar["baseline"],
                                   "line": bar["line"], "details": details}
            continue
        mean = float(np.mean(accs))
        promote = bool(mean >= bar["line"] - 1e-15)
        report["arms"][arm] = {"ready": True, "mean": mean, "acc": accs, "baseline": bar["baseline"],
                               "line": bar["line"], "margin": mean - bar["baseline"],
                               "promote": promote, "details": details}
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
        cvec = np.asarray([D.C_U500[i] for i in range(1, 10)] if seed == 0 else C_SEED[seed], float)
        out["seeds"][str(seed)] = {
            "ready": True, "acc": got.tolist(), "mean": float(got.mean()),
            "versus_m28e": _pack_diff(got - np.asarray(M28E[seed], float)),
            "versus_m26e": _pack_diff(got - np.asarray(H.LOGPOWER[seed], float)),
            "versus_c": _pack_diff(got - cvec),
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
        if a.arm not in screen_decision()["promote"]:
            raise SystemExit(f"{a.arm} is not promoted; confirmation was not started")
        _run_one(a.arm, a.subject, a.seed, "confirm")
        return
    if a.seed != 0 or int(a.subject) not in D.SCREEN:
        raise SystemExit("screen is subjects 1, 3, 8 and seed 0")
    _run_one(a.arm, a.subject, 0, "screen")


if __name__ == "__main__":
    main()
