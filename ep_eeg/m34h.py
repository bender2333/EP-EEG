"""M34H: a 22-angle head-model geodesic, and a fine-tune of M21C's CSP rows.

T session only. Arm 1 is the M33H shared seven-band filter, with each row
kept on the unit circle in the plane of its CAR and Laplacian rows. Arm 2
starts from the published M21C extremal-pair filters and takes Riemannian
steps of 5e-4 rad while the causal EMA and the lake graph stay as in M21C.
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
from . import m30h as R
from . import m33h as M33
from .m29h import row_angles

ARM_PLANE = "m34h_22dof_car_laplacian_geodesic"
ARM_CSP = "m34h_ep_refined_extremal_csp_m21c"
ARMS = (ARM_PLANE, ARM_CSP)
THETA = {ARM_PLANE: 1e-3, ARM_CSP: 5e-4}
U = 1500
PLANE_LINE = 0.7391666666666666
M21C_MEAN = 0.6782407407407408
M32E_MEAN = 0.6358024691358025
LAMBDA = 0.05
N_BANDS8 = 8
N_PER_BAND = 8
N_SRC = 64
NORM_TOL = 1e-8
ABS_S_MAX = 1.0
FILTER_FILE = D.ROOT / "data" / "m21c_csp_w0.npz"
FILTER_SHA256 = {
    1: "c7ae0d509657259ce9351091ff49e1894ab3119bc76e4f5b42fe514b3fbc193b",
    2: "f4893fbf70372b5d6955f2839dbeba303b148d720c02a7c046c497921efb6346",
    3: "20da66de5d93ecbc190ecb3c722d31a90184f3cd77733c28d2d9b4988c238bf2",
    4: "815912749cb70d751b88220da103b2c4a211da53ed3e0b2532c8c0ba1363fc21",
    5: "3ecd0cc9203eedf82109096d0f72ddc42f72e40e99817849b7e66d632a269d2a",
    6: "233b8b9100928fe8750ce4eafeec2341bb3cc20bd5e3e44d011ed45d537ab3b8",
    7: "a91050fe3a9d00650800e5e98dc37ebe6c7d7d6e933fffc8500eff76cb0165d2",
    8: "64ba213544643d3eb47a95b360eb05ccfbae252d26773a31544ecaa3daa51ada",
    9: "926f44c322015e65eadb874e704e6a2fcf3e623dd11c23ec69d5b9c9abe391a7",
}
BANDS8 = tuple((float(lo), float(lo + 4)) for lo in range(4, 36, 4))
M21C = {
    0: [0.75, 0.5833333333333334, 0.8020833333333334, 0.5416666666666666, 0.6875,
        0.4375, 0.8541666666666666, 0.7604166666666666, 0.7083333333333334],
    1: [0.7708333333333334, 0.59375, 0.7916666666666666, 0.5208333333333334,
        0.6458333333333334, 0.3854166666666667, 0.84375, 0.7395833333333334,
        0.7083333333333334],
    2: [0.78125, 0.5833333333333334, 0.8020833333333334, 0.5416666666666666,
        0.6770833333333334, 0.40625, 0.8854166666666666, 0.78125, 0.7291666666666666],
}
M32E = {
    0: [0.8125, 0.4583333333333333, 0.7395833333333334, 0.46875, 0.5,
        0.4270833333333333, 0.8125, 0.7916666666666666, 0.75],
    1: [0.7916666666666666, 0.4895833333333333, 0.8020833333333334, 0.5625,
        0.4270833333333333, 0.375, 0.78125, 0.78125, 0.7083333333333334],
    2: [0.8020833333333334, 0.5, 0.7395833333333334, 0.5520833333333334,
        0.4479166666666667, 0.4479166666666667, 0.71875, 0.7708333333333334,
        0.7083333333333334],
}
OUT = D.ROOT / "receipts" / "M34H"


def plane_basis(car, lap):
    """Orthonormal frame of span{car_row, laplacian_row}. Both inputs are unit rows."""
    u1 = np.array(car, float, copy=True)
    u2 = np.array(lap, float, copy=True)
    u2 -= np.sum(u2 * u1, axis=1)[:, None] * u1
    n = np.linalg.norm(u2, axis=1)
    if np.any(n <= 1e-8):
        raise ValueError("a CAR row and its Laplacian row are parallel")
    u2 /= n[:, None]
    return u1, u2


def plane_tangent(G, W, u1, u2):
    """Component of G that lies in the plane and is orthogonal to the current row."""
    g1 = np.sum(G * u1, axis=1)
    g2 = np.sum(G * u2, axis=1)
    plane = g1[:, None] * u1 + g2[:, None] * u2
    coef = np.sum(plane * W, axis=1)
    return plane - coef[:, None] * W


def retract_plane(W, u1, u2, fallback):
    c1 = np.sum(W * u1, axis=1)
    c2 = np.sum(W * u2, axis=1)
    R = c1[:, None] * u1 + c2[:, None] * u2
    nrm = np.linalg.norm(R, axis=1)
    dead = nrm <= 1e-18
    if np.any(dead):
        R = np.array(R, copy=True)
        R[dead] = np.asarray(fallback, float)[dead]
        nrm = np.linalg.norm(R, axis=1)
    R = R / nrm[:, None]
    return R, int(np.sum(dead))


def one_update_plane(g, xs, y, h):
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
    gt = plane_tangent(pooled, g["W"], g["U1"], g["U2"])
    step, scale, ang = R.tangent_step(gt, g["W"], g["theta"])
    updated, nrest = retract_plane(g["W"] + step, g["U1"], g["U2"], g["W0"])
    g["restored_rows"] += nrest
    g["W"] = updated
    M33._bind(g)
    z2, _ = R.encode_bands(g["Ws"], xs, g["mean"], g["std"])
    info = H.adapt_sense(g, z2, H.RMS_TARGET)
    info["angles"] = [ang]
    info["tangent_scale"] = scale
    return info


def prepare_plane(subject, seed):
    g = M33.prepare(subject, seed, M33.ARM_CAR)
    g["theta"] = float(THETA[ARM_PLANE])
    g["arm_m34"] = ARM_PLANE
    lap = M33.row_normalize(M33.laplacian_matrix())
    g["U1"], g["U2"] = plane_basis(g["W0"], lap)
    g["plane_residual"] = float(np.min(np.linalg.norm(
        lap - np.sum(lap * g["U1"], axis=1)[:, None] * g["U1"], axis=1)))
    return g


def train_plane(g, xs, y, subject, log=print, checkpoint=None):
    original = M33.one_update
    M33.one_update = one_update_plane
    try:
        return M33.train(g, xs, y, subject, log=log, checkpoint=checkpoint)
    finally:
        M33.one_update = original


def load_csp_raw(subject):
    subject = int(subject)
    key = f"A{subject:02d}"
    with np.load(FILTER_FILE) as z:
        raw = np.array(z[key], float, copy=True)
    digest = hashlib.sha256(np.ascontiguousarray(raw).tobytes()).hexdigest()
    if digest != FILTER_SHA256[subject]:
        raise RuntimeError(f"{key} CSP init hash {digest} does not match the preregistration")
    if raw.shape != (N_BANDS8, N_PER_BAND, D.NL):
        raise RuntimeError(f"unexpected CSP init shape {raw.shape}")
    return raw


def unit_rows(filters):
    out = np.array(filters, float, copy=True)
    flat = out.reshape(-1, out.shape[-1])
    nrm = np.linalg.norm(flat, axis=1)
    if np.any(nrm <= 1e-18):
        raise RuntimeError("a CSP row is zero")
    flat /= nrm[:, None]
    return out


def build_sources(init_seed, n_src=N_SRC, eta=D.ETA):
    """M21C free graph: one-way sources of width 64 into every small-lake neuron."""
    import cadence as cd
    from cadence.learning import Learner, LearnerConfig, evenodd_neuron_model
    src = D.build("spatial_hier", init_seed, eta=eta)
    ns = int(n_src)
    shift = ns - D.NL
    pre, post = src["pre"], src["post"]
    eff = np.asarray(src["lr"].brain.efficacy, float)
    path = src["path"]
    sense = path == D.PATHS["sense"]
    if np.any((pre[~sense] < D.NL) | (post[~sense] < D.NL)):
        raise RuntimeError("a free edge touches a source")
    small, big, out, n = D.layout(ns)
    rng = np.random.default_rng(init_seed)
    posts = small.ravel()
    pre_s, post_s, eff_s = [], [], []
    for s in range(ns):
        pre_s.append(np.full(len(posts), s, np.int64))
        post_s.append(posts.astype(np.int64))
        eff_s.append(rng.uniform(0.5, 1.5, size=len(posts)))
    pre_n = np.concatenate([pre[~sense] + shift, np.concatenate(pre_s)])
    post_n = np.concatenate([post[~sense] + shift, np.concatenate(post_s)])
    eff_n = np.concatenate([eff[~sense], np.concatenate(eff_s)])
    path_n = np.concatenate([path[~sense], np.full(ns * len(posts), D.PATHS["sense"], int)])
    conn = cd.Connectome.from_synapses(n, pre=pre_n, post=post_n)
    order = np.lexsort((pre_n, post_n))
    if not (np.array_equal(conn.pre, pre_n[order]) and np.array_equal(conn.post, post_n[order])):
        raise RuntimeError("synapse order does not match the connectome")
    eff_n, path_n = eff_n[order], path_n[order]
    pre_n, post_n = conn.pre, conn.post
    if np.any((pre_n < ns) & (post_n < ns)):
        raise RuntimeError("a source receives a synapse")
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
        "small": small, "big": big, "out": out, "owners": np.full(ns, -1, int),
        "eta": float(eta), "pl": pl,
    }


def band_windows(seg):
    from eval.preprocess import subwindows
    seg = np.asarray(seg, np.float64)
    out = []
    for lo, hi in BANDS8:
        sw = subwindows(D.bandpass(seg, lo, hi))
        if sw.shape[-1] != 125 or sw.shape[-2] != D.NL:
            raise RuntimeError(f"unexpected subwindow shape {sw.shape}")
        out.append(np.ascontiguousarray(np.transpose(sw, (0, 1, 3, 2))))
    return out


def logpower_filters(wins, W):
    n, sub = wins[0].shape[:2]
    parts = []
    for b, x in enumerate(wins):
        flat = np.ascontiguousarray(x.reshape(n * sub, x.shape[2], D.NL))
        v = np.einsum("cj,btj->btc", W[b], flat)
        power = np.mean(v * v, axis=1)
        parts.append(np.log(H.EPS + power).reshape(n, sub, W.shape[1]))
    return np.concatenate(parts, axis=-1)


def causal_features(train_lp, val_lp, lam=LAMBDA):
    """M21C causal EMA. Returns features and the baseline that entered each trial."""
    rows = train_lp.reshape(-1, train_lp.shape[-1])
    mu0 = rows.mean(axis=0)
    std = rows.std(axis=0)
    std = np.where(std < 1e-12, 1.0, std)

    def _walk(x, mu):
        out = np.empty_like(x)
        before = np.empty((len(x), x.shape[-1]))
        for i in range(len(x)):
            before[i] = mu
            out[i] = (x[i] - mu) / std
            mu = (1.0 - lam) * mu + lam * x[i].mean(axis=0)
        return out, before, mu

    ztr, before_tr, mu = _walk(train_lp, mu0.copy())
    zva, _before_va, mu = _walk(val_lp, mu)
    return (np.ascontiguousarray(ztr), np.ascontiguousarray(zva),
            np.ascontiguousarray(before_tr), np.ascontiguousarray(std), mu0)


def _features(wins_tr, wins_va, W):
    ztr, zva, before, std, mu0 = causal_features(
        logpower_filters(wins_tr, W), logpower_filters(wins_va, W), LAMBDA)
    return ztr, zva, before, std, mu0


def _grouped_deltas(g, jacs, nudged, opposite):
    beta = float(g["lr"].config.beta)
    ds = (np.asarray(nudged.state.activation) - np.asarray(opposite.state.activation)) / (2.0 * beta)
    eff = np.asarray(g["lr"].brain.efficacy, float)
    sense = g["path"] == D.PATHS["sense"]
    wrow = np.zeros((g["n"], g["ns"]))
    wrow[g["post"][sense], g["pre"][sense]] = eff[sense]
    dp = ds @ wrow
    n = max(len(dp), 1)
    out, cursor = [], 0
    for jac in jacs:
        k = jac.shape[1]
        sl = slice(cursor, cursor + k)
        out.append(np.einsum("bc,bcj->cj", dp[:, sl], jac) / n)
        cursor += k
    return out


def one_update_csp(g, x, y, h, windows, mu, std):
    drive = D.drive_of(g, x)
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
    jacs = []
    for b, wb in enumerate(windows):
        sl = slice(b * N_PER_BAND, (b + 1) * N_PER_BAND)
        _z, jac = H._log_jac(g["W"][b], wb, mu[:, sl], std[sl])
        jacs.append(jac)
    deltas = _grouped_deltas(g, jacs, nudged, opposite)
    g["lr"].brain = g["lr"].brain.with_parameters(efficacy=eff_now, bias=bias_now)
    G = np.concatenate(deltas, axis=0)
    Wflat = g["W"].reshape(N_SRC, D.NL)
    step, scale, ang = R.tangent_step(G, Wflat, g["theta"])
    updated = Wflat + step
    nrm = np.linalg.norm(updated, axis=1)
    dead = nrm <= 1e-18
    W0 = g["W0"].reshape(N_SRC, D.NL)
    if np.any(dead):
        updated = np.array(updated, copy=True)
        updated[dead] = W0[dead]
        nrm = np.linalg.norm(updated, axis=1)
        g["restored_rows"] += int(np.sum(dead))
    updated = updated / nrm[:, None]
    g["W"] = updated.reshape(N_BANDS8, N_PER_BAND, D.NL)
    return {"angles": [ang], "tangent_scale": scale}


def prepare_csp(subject, seed):
    g = build_sources(21000 + 100 * int(subject) + int(seed), N_SRC)
    g["leak"] = np.ones(g["n"], float)
    g["alpha"] = F.ALPHA_HALF
    g["seed"] = int(seed)
    g["theta"] = float(THETA[ARM_CSP])
    g["arm_m34"] = ARM_CSP
    g["W0"] = unit_rows(load_csp_raw(subject))
    g["W"] = g["W0"].copy()
    g["restored_rows"] = 0
    return g


def _row_pack(W, W0):
    flat, base = W.reshape(-1, D.NL), W0.reshape(-1, D.NL)
    num = np.sum(flat * base, axis=1)
    den = np.linalg.norm(flat, axis=1) * np.linalg.norm(base, axis=1)
    ang = np.arccos(np.clip(num / np.maximum(den, 1e-18), -1.0, 1.0))
    return {"mean": float(ang.mean()), "median": float(np.median(ang)), "max": float(ang.max())}


def _norm_rows(W):
    return float(np.max(np.abs(np.linalg.norm(W.reshape(-1, D.NL), axis=1) - 1.0)))


def train_csp(g, wins_tr, y_trial, subject, log=print, checkpoint=None):
    n_sub = int(D.M.N_SUB)
    n = len(y_trial)
    n_flat = n * n_sub
    y = np.repeat(np.asarray(y_trial, int), n_sub)
    rng = np.random.default_rng(24000 + 100 * int(subject) + int(g["seed"]))
    nb = max(1, n_flat // D.BATCH)
    refused = projected = refreshes = refresh_failures = 0
    slow, trace, step_angles = [], [], []
    cache = np.zeros((n_flat, len(g["big"].ravel())))
    t0 = time.time()
    take = np.random.default_rng(17017 + int(subject)).choice(n_flat, size=min(32, n_flat), replace=False)

    def encode():
        ztr, _zva, before, std, _mu0 = _features(wins_tr, wins_tr, g["W"])
        return ztr, before, std

    ztr, before, std = encode()
    X = ztr.reshape(n_flat, N_SRC)
    try:
        diag0 = D.diagnose(g, X[take], y[take])
    except Exception as exc:
        diag0 = {"error": str(exc)}
    for u in range(U):
        ztr, before, std = encode()
        X = ztr.reshape(n_flat, N_SRC)
        if u % nb == 0:
            fresh = F.refresh_cache(g, X)
            refreshes += 1
            if fresh is None:
                refresh_failures += 1
            else:
                cache = fresh
            perm = rng.permutation(n_flat)
        sl = perm[(u % nb) * D.BATCH:(u % nb + 1) * D.BATCH]
        trial, sub = np.divmod(sl, n_sub)
        ts = time.time()
        try:
            h = E._cache_previous(cache, sl)
            windows = [wb[trial, sub] for wb in wins_tr]
            info = one_update_csp(g, X[sl], y[sl], h, windows, before[trial], std)
            if D.project(g):
                projected += 1
            step_angles.append(info["angles"])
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
        if want_sample or want_ckpt or (u + 1) % 250 == 0 or u + 1 == U:
            ztr, before, std = encode()
            X = ztr.reshape(n_flat, N_SRC)
        if want_sample or want_ckpt:
            try:
                diag = D.diagnose(g, X[take], y[take])
                ang = _row_pack(g["W"], g["W0"])
                snap = {"u": int(u + 1), "source_abs_s": H._layer(diag, "source", "abs_s"),
                        "small_slope": H._layer(diag, "small", "abs_slope"),
                        "mean_angle": ang["mean"], "norm_error": _norm_rows(g["W"])}
            except Exception as exc:
                snap = {"u": int(u + 1), "error": str(exc), "source_abs_s": None}
            if want_sample:
                trace.append(snap)
            if want_ckpt:
                checkpoint(u + 1, snap, ztr)
        if (u + 1) % 250 == 0 or u + 1 == U:
            sabs = None if snap is None else snap.get("source_abs_s")
            mang = None if snap is None else snap.get("mean_angle")
            log(f"u={u + 1} refused={refused} med_step={float(np.median(slow)):.3f}s "
                f"|s|={sabs} angle={mang} t={time.time() - t0:.0f}")
    diag1, slope = None, None
    if slow and len(slow) == U:
        try:
            diag1 = D.diagnose(g, X[take], y[take])
            slope = diag1["layers"]["small"]["abs_slope"]
        except Exception as exc:
            diag1 = {"error": str(exc)}
    return {
        "updates": 0 if not slow else int(len(slow)), "refused": refused, "projections": projected,
        "refreshes": refreshes, "refresh_failures": refresh_failures,
        "wall_s": time.time() - t0, "median_step_s": float(np.median(slow)) if slow else None,
        "crashed": bool(not slow or len(slow) < U), "diag_init": diag0, "diag_final": diag1,
        "small_slope": slope, "source_trace": trace, "step_angles": step_angles,
        "restored_rows": int(g["restored_rows"]),
        "certified_end": bool(E.certificate_now(g).get("certified")),
        "final_train_features": None if not slow or len(slow) < U else ztr,
    }


def sign_flip(d):
    """Exact two-sided paired sign-flip. p is the share of the 512 sign vectors."""
    d = np.asarray(d, float).reshape(-1)
    if d.size != 9:
        raise ValueError("the sign-flip test is defined on nine subjects")
    stat = float(d.sum())
    count = 0
    idx = np.arange(9)
    for mask in range(1 << 9):
        signs = np.where(((mask >> idx) & 1) == 0, 1.0, -1.0)
        if abs(float(np.dot(signs, d))) >= abs(stat) - 1e-9:
            count += 1
    win = int((d > 1e-12).sum())
    loss = int((d < -1e-12).sum())
    return {"mean": float(d.mean()), "sum": stat, "win": win, "tie": int(d.size) - win - loss,
            "loss": loss, "p": count / float(1 << 9)}


def _layers(g, sources, y, ytr):
    sc, feats, A, ok = E.evaluate_ordered(g, sources, y, ytr)
    feats = dict(feats)
    feats["outlet"] = D.trial_mean(A[:, :, g["out"]], ok)
    saved = g["alpha"]
    g["alpha"] = 0.0
    try:
        sc0, _, _, _ = E.evaluate_ordered(g, sources, y, ytr)
    finally:
        g["alpha"] = saved
    sc["acc_alpha0"] = sc0["acc"]
    return sc, feats


def _ledger(rec, kind):
    path = D.ROOT / "results.tsv"
    test = rec.get("test") or {}
    status = "crash" if rec.get("crashed") else "screen"
    row = (f"{rec.get('env', {}).get('commit', 'unknown')}\tM34H\t{rec['arm']}\t"
           f"{test.get('kappa', float('nan')):.6f}\t{test.get('acc', float('nan')):.6f}\t"
           f"{test.get('settle_rate', float('nan')):.4f}\t{rec['seed']}\t{rec.get('wall_s', float('nan')):.1f}\t"
           f"{status}\tA{rec['subject']:02d} U={rec['U']} {kind}\n")
    with path.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(row)
        f.flush()
        fcntl.flock(f, fcntl.LOCK_UN)


def _receipt(arm, subject, seed):
    for kind in ("screen", "confirm", "direct"):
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


def finished_plane(rec):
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
    err = (rec.get("norm_error") or {}).get("shared")
    return err is not None and float(err) <= NORM_TOL


def finished_csp(rec):
    if rec is None or rec.get("crashed") or not rec.get("certified_end"):
        return False
    if not rec.get("cert_init", {}).get("certified") or rec.get("symmetry_gap") != 0.0:
        return False
    test = rec.get("test") or {}
    if test.get("settle_rate", 0) < 0.98:
        return False
    updates = max(int(rec.get("train", {}).get("updates", 1)), 1)
    if rec.get("train", {}).get("refused", 0) / updates > 0.02:
        return False
    err = (rec.get("norm_error") or {}).get("rows")
    return err is not None and float(err) <= NORM_TOL


def valid_plane(rec):
    return finished_plane(rec) and _abs_s_bounded(rec)


def screen_decision():
    accs, details, ready = [], [], True
    for subject in D.SCREEN:
        rec, _kind = _receipt(ARM_PLANE, subject, 0)
        if not valid_plane(rec):
            ready = False
            details.append({"subject": subject, "missing": rec is None,
                            "acc": None if not rec or "test" not in rec else rec["test"].get("acc")})
            break
        accs.append(rec["test"]["acc"])
        details.append({"subject": subject, "acc": rec["test"]["acc"], "kappa": rec["test"]["kappa"],
                        "source_abs_s": rec["abs_s"]["source"], "mean_angle": rec.get("mean_angle")})
    report = {"arm": ARM_PLANE, "line": PLANE_LINE, "ready": ready, "promote": False, "details": details}
    if ready:
        mean = float(np.mean(accs))
        report.update({"mean": mean, "acc": accs, "promote": bool(mean >= PLANE_LINE - 1e-15)})
    return report


def _nine(arm, seed, predicate):
    accs = []
    for subject in range(1, 10):
        rec, _kind = _receipt(arm, subject, seed)
        if not predicate(rec):
            return None
        accs.append(rec["test"]["acc"])
    return accs


def paired(arm):
    predicate = finished_plane if arm == ARM_PLANE else finished_csp
    out = {"arm": arm, "seeds": {}, "subject_mean": {"ready": False}}
    got_seeds = []
    base = {"m21c": [], "m32e": []}
    for seed in (0, 1, 2):
        got = _nine(arm, seed, predicate)
        if got is None:
            out["seeds"][str(seed)] = {"ready": False}
            continue
        got = np.asarray(got, float)
        b21 = np.asarray(M21C[seed], float)
        b32 = np.asarray(M32E[seed], float)
        got_seeds.append(got)
        base["m21c"].append(b21)
        base["m32e"].append(b32)
        out["seeds"][str(seed)] = {"ready": True, "acc": got.tolist(), "mean": float(got.mean()),
                                   "versus_m21c": sign_flip(got - b21),
                                   "versus_m32e": sign_flip(got - b32)}
    if len(got_seeds) == 3:
        got_m = np.mean(np.stack(got_seeds, 0), axis=0)
        m21 = np.mean(np.stack(base["m21c"], 0), axis=0)
        m32 = np.mean(np.stack(base["m32e"], 0), axis=0)
        out["subject_mean"] = {"ready": True, "acc": got_m.tolist(), "mean": float(got_m.mean()),
                               "versus_m21c": sign_flip(got_m - m21),
                               "versus_m32e": sign_flip(got_m - m32)}
    return out


def crown_csp():
    cells = []
    ok = True
    for seed in (0, 1, 2):
        for subject in range(1, 10):
            rec, _kind = _receipt(ARM_CSP, subject, seed)
            good = finished_csp(rec)
            cells.append({"subject": subject, "seed": seed, "ok": good,
                          "acc": None if not rec or "test" not in rec else rec["test"].get("acc")})
            ok = ok and good
    stats = paired(ARM_CSP)
    sm = stats["subject_mean"]
    beat = bool(sm.get("ready") and sm["mean"] > M21C_MEAN and sm["versus_m21c"]["p"] < 0.05)
    return {"certificates": ok, "n_ok": int(sum(c["ok"] for c in cells)), "cells": cells,
            "subject_mean": sm, "crown": bool(ok and beat)}


def _write(rec, kind):
    from ep_eeg.m13_common import env_info, write_receipt
    rec["env"] = env_info()
    rec["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    path = OUT / kind / f"{rec['arm']}_A{rec['subject']:02d}_s{rec['seed']}_U{U}.json"
    write_receipt(path, rec)
    _ledger(rec, kind)
    return path


def run_plane(subject, seed, kind, log=print):
    t0 = time.time()
    bands = M33.S.BANDS7 if hasattr(M33, "S") else None
    from . import m31h as S
    bands = S.BANDS7
    seal = D.seal_or_stop()
    data = D.load_t(subject)
    g = prepare_plane(subject, seed)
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
    yva = np.asarray(data["val"]["y"], int)
    ytr = np.asarray(data["train"]["y"], int)
    sense = D.condition_sensory(g, ztr)
    cert0 = E.certificate_now(g)
    if not cert0.get("certified"):
        raise RuntimeError(f"init certificate failed: {cert0}")
    checkpoints = {}

    def on_ckpt(u, snap):
        te, te_feats = _layers(g, R.encode_trials(g, wins_va), yva, ytr)
        tr_sc, tr_feats = _layers(g, R.encode_trials(g, wins_tr), ytr, ytr)
        te.pop("pred", None)
        tr_sc.pop("pred", None)
        checkpoints[str(u)] = {"u": int(u), "test": te, "train_acc": tr_sc.get("acc"),
                               "probes": D.probes(tr_feats, ytr, te_feats, yva),
                               "source_abs_s": snap.get("source_abs_s"),
                               "mean_angle": snap.get("mean_angle")}
        log(f"checkpoint u={u} acc={te.get('acc')} |s|={snap.get('source_abs_s')} angle={snap.get('mean_angle')}")

    tr = train_plane(g, xs, y, subject, log=log, checkpoint=on_ckpt)
    step_angles = tr.pop("step_angles")
    wpath = OUT / "weights" / f"{ARM_PLANE}_A{subject:02d}_s{seed}_U{U}.npz"
    wpath.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(wpath, W=g["W"], W0=g["W0"], U1=g["U1"], U2=g["U2"],
                        eff=np.asarray(g["lr"].brain.efficacy, float),
                        bias=np.asarray(g["lr"].brain.bias, float))
    ang = M33._angle_pack(g)
    ang_arr = np.asarray(step_angles, float) if step_angles else np.zeros((0, 1))
    rec = {
        "stage": "M34H", "kind": kind, "arm": ARM_PLANE, "subject": int(subject), "seed": int(seed),
        "U": U, "theta": float(THETA[ARM_PLANE]), "plane_residual": g["plane_residual"],
        "alpha": float(g["alpha"]), "bands": [list(b) for b in bands],
        "cert_init": cert0, "sense_condition": sense, "train": tr,
        "crashed": bool(tr["crashed"]), "certified_end": bool(tr["certified_end"]),
        "symmetry_gap": E.symmetry_gap(g), "small_slope": tr.get("small_slope"),
        "abs_s": {"source": H._layer(tr.get("diag_final"), "source", "abs_s"),
                  "small": H._layer(tr.get("diag_final"), "small", "abs_s"),
                  "big": H._layer(tr.get("diag_final"), "big", "abs_s")},
        "source_trace": tr.get("source_trace"), "angle": ang, "mean_angle": ang["mean"],
        "norm_error": {"shared": M33._norm_error(g)},
        "step_angle_median": None if ang_arr.size == 0 else float(np.median(ang_arr)),
        "restored_rows": tr.get("restored_rows"), "checkpoints": checkpoints,
        "e_seal": seal, "weights": str(wpath.relative_to(D.ROOT)), "wall_s": time.time() - t0,
    }
    if not tr["crashed"]:
        te, te_feats = _layers(g, R.encode_trials(g, wins_va), yva, ytr)
        tr_sc, tr_feats = _layers(g, R.encode_trials(g, wins_tr), ytr, ytr)
        pred = te.pop("pred")
        tr_sc.pop("pred", None)
        rec.update({"test": te, "train_score": tr_sc, "pred": pred, "y": yva.tolist(),
                    "probes": D.probes(tr_feats, ytr, te_feats, yva)})
        rec["trajectory"] = []
        for mark in (500, 1000):
            ck = checkpoints.get(str(mark))
            if ck:
                rec["trajectory"].append({"u": mark, "acc": ck["test"]["acc"], "kappa": ck["test"]["kappa"],
                                          "train_acc": ck["train_acc"], "mean_angle": ck["mean_angle"],
                                          "source_abs_s": ck["source_abs_s"],
                                          "source_lda": ck["probes"]["source"]["acc_val"],
                                          "small_lda": ck["probes"]["small"]["acc_val"],
                                          "big_lda": ck["probes"]["big"]["acc_val"],
                                          "outlet_lda": ck["probes"]["outlet"]["acc_val"]})
        rec["trajectory"].append({"u": U, "acc": te["acc"], "kappa": te["kappa"],
                                  "train_acc": tr_sc.get("acc"), "mean_angle": rec["mean_angle"],
                                  "source_abs_s": rec["abs_s"]["source"],
                                  "source_lda": rec["probes"]["source"]["acc_val"],
                                  "small_lda": rec["probes"]["small"]["acc_val"],
                                  "big_lda": rec["probes"]["big"]["acc_val"],
                                  "outlet_lda": rec["probes"]["outlet"]["acc_val"]})
    path = _write(rec, kind)
    log(f"DONE acc={None if 'test' not in rec else rec['test']['acc']} |s|={rec['abs_s']['source']} -> {path}")
    return rec


def run_csp(subject, seed, kind, log=print):
    t0 = time.time()
    seal = D.seal_or_stop()
    data = D.load_t(subject)
    g = prepare_csp(subject, seed)
    ytr = np.asarray(data["train"]["y"], int)
    yva = np.asarray(data["val"]["y"], int)
    wins_tr = band_windows(data["train"]["seg"])
    wins_va = band_windows(data["val"]["seg"])
    ztr, zva, _before, _std, _mu0 = _features(wins_tr, wins_va, g["W"])
    xtr = ztr.reshape(-1, N_SRC)
    sense = D.condition_sensory(g, xtr)
    cert0 = E.certificate_now(g)
    if not cert0.get("certified"):
        raise RuntimeError(f"init certificate failed: {cert0}")
    checkpoints = {}

    def on_ckpt(u, snap, z_now):
        _ztr, zva_now, _b, _s, _m = _features(wins_tr, wins_va, g["W"])
        te, te_feats = _layers(g, zva_now, yva, ytr)
        tr_sc, tr_feats = _layers(g, z_now, ytr, ytr)
        te.pop("pred", None)
        tr_sc.pop("pred", None)
        checkpoints[str(u)] = {"u": int(u), "test": te, "train_acc": tr_sc.get("acc"),
                               "probes": D.probes(tr_feats, ytr, te_feats, yva),
                               "source_abs_s": snap.get("source_abs_s"),
                               "mean_angle": snap.get("mean_angle")}
        log(f"checkpoint u={u} acc={te.get('acc')} |s|={snap.get('source_abs_s')} angle={snap.get('mean_angle')}")

    tr = train_csp(g, wins_tr, ytr, subject, log=log, checkpoint=on_ckpt)
    step_angles = tr.pop("step_angles")
    final_z = tr.pop("final_train_features")
    wpath = OUT / "weights" / f"{ARM_CSP}_A{subject:02d}_s{seed}_U{U}.npz"
    wpath.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(wpath, W=g["W"], W0=g["W0"],
                        eff=np.asarray(g["lr"].brain.efficacy, float),
                        bias=np.asarray(g["lr"].brain.bias, float))
    ang = _row_pack(g["W"], g["W0"])
    ang_arr = np.asarray(step_angles, float) if step_angles else np.zeros((0, 1))
    rec = {
        "stage": "M34H", "kind": kind, "arm": ARM_CSP, "subject": int(subject), "seed": int(seed),
        "U": U, "theta": float(THETA[ARM_CSP]), "lambda": LAMBDA, "n_sources": N_SRC,
        "alpha": float(g["alpha"]), "bands": [list(b) for b in BANDS8],
        "csp_init": "published_m21c_weight", "cert_init": cert0, "sense_condition": sense,
        "train": tr, "crashed": bool(tr["crashed"]), "certified_end": bool(tr["certified_end"]),
        "symmetry_gap": E.symmetry_gap(g), "small_slope": tr.get("small_slope"),
        "abs_s": {"source": H._layer(tr.get("diag_final"), "source", "abs_s"),
                  "small": H._layer(tr.get("diag_final"), "small", "abs_s"),
                  "big": H._layer(tr.get("diag_final"), "big", "abs_s")},
        "source_trace": tr.get("source_trace"), "angle": ang, "mean_angle": ang["mean"],
        "norm_error": {"rows": _norm_rows(g["W"])},
        "step_angle_median": None if ang_arr.size == 0 else float(np.median(ang_arr)),
        "restored_rows": tr.get("restored_rows"), "checkpoints": checkpoints,
        "e_seal": seal, "weights": str(wpath.relative_to(D.ROOT)), "wall_s": time.time() - t0,
    }
    if not tr["crashed"]:
        zva = _features(wins_tr, wins_va, g["W"])[1]
        te, te_feats = _layers(g, zva, yva, ytr)
        tr_sc, tr_feats = _layers(g, final_z if final_z is not None else ztr, ytr, ytr)
        pred = te.pop("pred")
        tr_sc.pop("pred", None)
        rec.update({"test": te, "train_score": tr_sc, "pred": pred, "y": yva.tolist(),
                    "probes": D.probes(tr_feats, ytr, te_feats, yva)})
    path = _write(rec, kind)
    log(f"DONE acc={None if 'test' not in rec else rec['test']['acc']} angle={rec['mean_angle']} -> {path}")
    return rec


def _run_one(arm, subject, seed, kind):
    rec, found = _receipt(arm, subject, seed)
    if rec is not None:
        print("exists", arm, subject, seed, found, flush=True)
        return
    log = lambda m, arm=arm, s=subject, seed=seed: print(f"[{arm} A{s:02d} s{seed}] {m}", flush=True)
    if arm == ARM_PLANE:
        run_plane(subject, seed, kind, log=log)
    else:
        run_csp(subject, seed, kind, log=log)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("screen")
    s.add_argument("--subject", type=int, required=True)
    s.add_argument("--seed", type=int, default=0)
    c = sub.add_parser("confirm")
    c.add_argument("--subject", type=int, required=True)
    c.add_argument("--seed", type=int, required=True)
    d = sub.add_parser("direct")
    d.add_argument("--subject", type=int, required=True)
    d.add_argument("--seed", type=int, required=True)
    sub.add_parser("decide")
    p = sub.add_parser("paired")
    p.add_argument("--arm", choices=ARMS, required=True)
    sub.add_parser("crown")
    a = ap.parse_args(argv)
    if a.cmd == "decide":
        print(json.dumps(screen_decision(), indent=2))
        return
    if a.cmd == "paired":
        print(json.dumps(paired(a.arm), indent=2))
        return
    if a.cmd == "crown":
        print(json.dumps(crown_csp(), indent=2))
        return
    if a.cmd == "screen":
        if a.seed != 0 or int(a.subject) not in D.SCREEN:
            raise SystemExit("screen is subjects 1, 3, 8 and seed 0")
        _run_one(ARM_PLANE, a.subject, 0, "screen")
        return
    if a.cmd == "confirm":
        if not screen_decision().get("promote"):
            raise SystemExit("the 22-dof arm is not promoted; confirmation was not started")
        _run_one(ARM_PLANE, a.subject, a.seed, "confirm")
        return
    _run_one(ARM_CSP, a.subject, a.seed, "direct")


if __name__ == "__main__":
    main()
