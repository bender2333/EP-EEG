"""M20E: leak in the symmetric energy, and a slow envelope on the columns.

T session only. Constants and promotion rules are reports/M20E_prereg.md.
g = 1 recovers arm C's fixed point. A larger g is a stiffer leak, not a new synapse.
"""
from __future__ import annotations
import argparse, os, time
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS", "M14_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("MNE_DATA", "/workspace/mne_data")

import numpy as np

from . import m14 as M
from .m18_mech import NAMES, hop_gain, layer_index

TAU_SMALL, TAU_BIG, TAU_ENV, DT_WIN = 0.020, 0.100, 0.500, 0.250
# Exact preregistered ratios. 0.02/0.1 is not a binary 0.2; the stage uses 1/5.
G_SMALL = 5.0
G_SOFT = 0.2
ALPHA = float(np.exp(-DT_WIN / TAU_ENV))
ARMS = ("C", "stiff_local", "soft_front", "carry0", "carry")
ELIGIBLE = ("stiff_local", "soft_front", "carry")
ORDERED = {"carry0": 0.0, "carry": ALPHA}
SCREEN = (1, 3, 8)
U_SCREEN = 500
TRIAL_BATCH = 4
STEP_LIMIT_S = 8.0
OUT = M.ROOT / "receipts" / "M20E"


def seal_or_stop():
    from ep_eeg.m13_common import e_seal
    seal = e_seal()
    if seal["matches"]:
        raise RuntimeError(f"E files present during an M20E T-only run: {seal['matches'][:3]}")
    return seal


def roles(g):
    role = np.full(g["n"], "other", dtype=object)
    role[:g["ns"]] = "source"
    front = np.asarray(g["entry"]).ravel()
    role[front[front >= 0]] = "front"
    if g["pools"] is not None:
        role[np.asarray(g["pools"], int)] = "pool"
    if len(g["cols"]):
        role[np.asarray(g["cols"], int)] = "column"
    role[np.asarray(g["out"], int)] = "outlet"
    return role


def leak_vector(g, arm):
    gv = np.ones(g["n"], float)
    role = roles(g)
    if arm == "stiff_local":
        gv[(role == "front") | (role == "pool")] = G_SMALL
    elif arm == "soft_front":
        gv[role == "front"] = G_SOFT
    elif arm not in ARMS:
        raise ValueError(arm)
    return gv


def prepare(arm, subject, seed=0):
    if arm not in ARMS:
        raise ValueError(arm)
    g = M.build("C", 14500 + 100 * subject + seed, eta=0.3)
    g["leak"] = leak_vector(g, arm)
    g["arm_m20"] = arm
    g["alpha"] = ORDERED.get(arm, 0.0)
    return g


def _physical(g):
    brain = g["lr"].brain
    return np.asarray(brain.efficacy, float).copy(), np.asarray(brain.bias, float).copy()


def _install(g, eff, bias):
    g["lr"].brain = g["lr"].brain.with_parameters(efficacy=np.asarray(eff, float), bias=np.asarray(bias, float))


def scale_nudge(nudge, gv):
    if nudge is None:
        return None
    from dataclasses import replace
    return replace(nudge, mask=np.asarray(nudge.mask, float) / gv)


def equilibrate_energy(g, drive, state=None, nudge=None, budget=None, tol=None):
    """Settle v = (W ρ + b + I + nudge) / g, then restore the physical parameters."""
    budget = M.BUDGET if budget is None else budget
    tol = M.TOL if tol is None else tol
    eff, bias = _physical(g)
    gv = np.asarray(g["leak"], float)
    post = g["conn"].post
    try:
        _install(g, eff / gv[post], bias / gv)
        eq = g["lr"].brain.equilibrate(
            np.asarray(drive, float) / gv, budget=budget, tolerance=tol, damping=3,
            state=state, nudge=scale_nudge(nudge, gv))
        return eq
    finally:
        _install(g, eff, bias)


def project_g(g, cap=M.CAP):
    """Row-mass cap on the scaled efficacies |W| / g_post. Physical W stays symmetric."""
    lr, c, ff, L, n, ns = g["lr"], g["conn"], g["ff"], g["lip"], g["n"], g["ns"]
    gv = np.asarray(g["leak"], float)
    eff = np.asarray(lr.brain.efficacy, float).copy()
    changed = False
    scal = ff & g["pl"]
    for _ in range(100):
        inc = np.bincount(c.post, np.abs(eff) / gv[c.post] * L[c.pre] * ff, minlength=n)
        inc[:ns] = 0
        over = inc > cap * (1 - 1e-9)
        if not over.any():
            break
        f = np.ones(n)
        f[over] = cap / inc[over] * (1 - 1e-6)
        eff = eff * np.where(scal, np.minimum(f[c.post], f[c.pre]), 1.0)
        changed = True
    if changed:
        lr.brain = lr.brain.with_parameters(efficacy=eff, bias=np.asarray(lr.brain.bias, float))
    return changed


def symmetry_gap(g):
    rev = np.asarray(g["lr"].reverse)
    eff = np.asarray(g["lr"].brain.efficacy, float)
    idx = np.arange(len(rev))
    m = (rev >= 0) & (idx < rev)
    if not np.any(m):
        return 0.0
    return float(np.max(np.abs(eff[idx[m]] - eff[rev[m]])))


def certificate_now(g):
    eff, bias = _physical(g)
    gv = np.asarray(g["leak"], float)
    try:
        _install(g, eff / gv[g["conn"].post], bias / gv)
        return M.certificate(g)
    finally:
        _install(g, eff, bias)


def _phases(g, drive, y):
    from cadence.learning import LearningPhaseError
    lr = g["lr"]
    beta = float(lr.config.beta)
    target = lr.targets(np.asarray(y))
    tol = float(lr.config.tolerance)
    phases = {}
    phases["free"] = equilibrate_energy(g, drive, budget=int(lr.config.free_steps), tol=tol)
    if not np.all(phases["free"].converged):
        raise LearningPhaseError("free", phases)
    for name, sign in (("nudged", 1.0), ("opposite", -1.0)):
        phases[name] = equilibrate_energy(
            g, drive, state=phases["free"].state, budget=int(lr.config.nudged_steps), tol=tol,
            nudge=lr.nudge_for(target, sign * beta))
        if not np.all(phases[name].converged):
            raise LearningPhaseError(name, phases)
    return phases["free"], phases["nudged"], phases["opposite"]


def leak_step(g, X, y):
    free, nudged, opposite = _phases(g, M.drive(g, X), y)
    g["lr"].update(free.state, nudged.state, opposite.state)
    project_g(g)


def baseline_step(g, X, y):
    M.ep_step(g, X, y)
    M.project(g)


def _window_batch(g, X_win, y_trial, alpha, h):
    """One time index. X_win is (batch, d). h is the previous column activation."""
    drive = np.zeros((len(X_win), g["n"]))
    drive[:, :g["ns"]] = X_win
    if alpha != 0.0:
        drive[:, g["cols"]] += alpha * h
    free, nudged, opposite = _phases(g, drive, y_trial)
    h_next = np.asarray(free.state.activation)[:, g["cols"]]
    edges, neurons = g["lr"].contrast(free.state, nudged.state, opposite.state)
    return h_next, edges, neurons


def carry_step(g, X_trials, y_trials):
    """Average the eleven window contrasts, then one update. alpha is clamped input."""
    alpha = float(g["alpha"])
    B = len(X_trials)
    h = np.zeros((B, len(g["cols"])))
    edges, neurons = [], []
    for t in range(M.N_SUB):
        h, e, b = _window_batch(g, X_trials[:, t], y_trials, alpha, h)
        edges.append(e)
        neurons.append(b)
    lr = g["lr"]
    lr.apply(float(lr.config.eta) * np.mean(edges, 0), float(lr.config.eta_bias) * np.mean(neurons, 0))
    project_g(g)


def _med(values):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return None
    return float(np.median(values))


def _layer_table(g, s_free, ds, slope):
    lid = layer_index(g)
    out = {}
    for i, name in enumerate(NAMES):
        m = lid == i
        if not np.any(m):
            continue
        out[name] = {
            "n": int(m.sum()),
            "abs_s": _med(np.mean(np.abs(s_free[:, m]), 0)),
            "abs_delta": _med(np.mean(ds[:, m], 0)),
            "abs_slope": _med(np.mean(slope[:, m], 0)),
        }
    return out


def _hop(g, slope_m):
    conn = g["lr"].brain.connectome
    w = np.asarray(g["lr"].brain.weights, float) / np.asarray(g["leak"], float)[conn.post]
    lid = layer_index(g)
    gains = {}
    for a, b in ((0, 1), (1, 2), (2, 3), (3, 4), (4, 3), (3, 2), (2, 1), (2, 4), (4, 2)):
        gains[f"{NAMES[a]}->{NAMES[b]}"] = hop_gain(conn.pre, conn.post, w, slope_m, lid, lid, a, b)
    return gains


def jacobian_cond(g, v):
    """2-norm condition number of J = -diag(g) + W_phys * ρ' on free neurons."""
    v = np.asarray(v, float).ravel()
    slope = np.asarray(g["model"].slope_at(v[None, :]), float).ravel()
    free = np.ones(g["n"], bool)
    free[:g["ns"]] = False
    idx = np.flatnonzero(free)
    inv = np.full(g["n"], -1, int)
    inv[idx] = np.arange(idx.size)
    conn = g["conn"]
    eff = np.asarray(g["lr"].brain.efficacy, float)
    both = free[conn.pre] & free[conn.post]
    m = idx.size
    J = np.zeros((m, m))
    np.add.at(J, (inv[conn.post[both]], inv[conn.pre[both]]), eff[both] * slope[conn.pre[both]])
    J.flat[::m + 1] -= np.asarray(g["leak"], float)[idx]
    singular = np.linalg.svd(J, compute_uv=False)
    lo = float(singular[-1]) if singular.size else 0.0
    hi = float(singular[0]) if singular.size else 0.0
    cond = float("inf") if lo <= 0 else hi / lo
    return {"cond": cond, "sigma_max": hi, "sigma_min": lo, "n_free": int(m)}


def _batch32(data, subject):
    X = data["Xtr"].reshape(-1, data["Xtr"].shape[-1])
    y = np.repeat(data["ytr"], M.N_SUB)
    rng = np.random.default_rng(17017 + subject)
    take = rng.choice(len(X), size=32, replace=False)
    return X[take], y[take]


def measure_batch(g, X, y, n_cond=4):
    free, nudged, opposite = _phases(g, M.drive(g, X), y)
    s_free = np.asarray(free.state.activation)
    ds = np.abs(np.asarray(nudged.state.activation) - np.asarray(opposite.state.activation))
    slope = np.abs(g["model"].slope_at(np.asarray(free.state.v)))
    v = np.asarray(free.state.v)
    conds = [jacobian_cond(g, v[i]) for i in range(min(n_cond, len(X)))]
    finite = [c["cond"] for c in conds if np.isfinite(c["cond"])]
    return {
        "phase_ok": {
            "free": float(np.mean(free.converged)),
            "nudged": float(np.mean(nudged.converged)),
            "opposite": float(np.mean(opposite.converged)),
        },
        "layers": _layer_table(g, s_free, ds, slope),
        "hop_gain": _hop(g, np.mean(slope, 0)),
        "jacobian_cond_median": None if not finite else float(np.median(finite)),
        "jacobian": conds,
        "symmetry_gap": symmetry_gap(g),
    }


def gain_ratio(arm_measure, ones_measure, layer):
    a = arm_measure["layers"].get(layer, {}).get("abs_delta")
    b = ones_measure["layers"].get(layer, {}).get("abs_delta")
    if a is None or b is None or b == 0:
        return None
    return float(a / b)


def ratio_against_unit(g, X, y):
    """|Δs| at the arm's g divided by |Δs| at g = 1, same physical W."""
    own = measure_batch(g, X, y)
    saved = g["leak"].copy()
    g["leak"] = np.ones(g["n"], float)
    try:
        unit = measure_batch(g, X, y)
    finally:
        g["leak"] = saved
    ratios = {name: gain_ratio(own, unit, name) for name in ("front", "pool", "column", "outlet")}
    return own, unit, ratios


def load_t(subject):
    seal_or_stop()
    return M.load(subject, "val")


def settle_flat(g, X):
    """X is (rows, d). Returns activation (rows, n) and a converged mask."""
    A, OK = [], []
    for i in range(0, len(X), 512):
        eq = equilibrate_energy(g, M.drive(g, X[i:i + 512]), budget=M.BUDGET, tol=M.EVAL_TOL)
        a = np.asarray(eq.state.activation)
        A.append(a)
        OK.append(np.asarray(eq.converged) & np.all(np.isfinite(a), 1))
    return np.concatenate(A), np.concatenate(OK)


def settle_ordered(g, X):
    """X is (trials, 11, d). Columns see alpha times the previous free activation."""
    n = len(X)
    A = np.zeros((n, M.N_SUB, g["n"]))
    OK = np.zeros((n, M.N_SUB), bool)
    alpha = float(g["alpha"])
    cols = g["cols"]
    for start in range(0, n, 32):
        sl = X[start:start + 32]
        B = len(sl)
        h = np.zeros((B, len(cols)))
        for t in range(M.N_SUB):
            drive = np.zeros((B, g["n"]))
            drive[:, :g["ns"]] = sl[:, t]
            if alpha != 0.0:
                drive[:, cols] += alpha * h
            eq = equilibrate_energy(g, drive, budget=M.BUDGET, tol=M.EVAL_TOL)
            act = np.asarray(eq.state.activation)
            A[start:start + B, t] = act
            OK[start:start + B, t] = np.asarray(eq.converged) & np.all(np.isfinite(act), 1)
            h = act[:, cols]
    return A, OK


def evaluate(g, X, y, ytr):
    from eval.scoring import aggregate, fallback_class, score
    n = len(X)
    if g.get("arm_m20") == "carry":
        A, ok = settle_ordered(g, X)
    else:
        flat, okf = settle_flat(g, X.reshape(n * M.N_SUB, -1))
        A = flat.reshape(n, M.N_SUB, g["n"])
        ok = okf.reshape(n, M.N_SUB)
    act = A[:, :, g["out"]]
    pred, rej = aggregate(act, ok, fallback_class(ytr))
    s = score(y, pred, ok)
    s["pred"] = pred
    return s, A, ok


def _trial_mean(layer, ok):
    w = ok.astype(float)[..., None]
    return (layer * w).sum(1) / np.maximum(w.sum(1), 1.0)


def outlet_margin(act, ok):
    """act (n, 11, 4). Margin is top minus second of the mean over converged windows."""
    mean = _trial_mean(act, ok)
    order = np.sort(mean, axis=1)
    margin = order[:, -1] - order[:, -2]
    spread = mean.std(axis=1)
    return {"margin_mean": float(np.mean(margin)), "margin_std": float(np.std(margin)),
            "outlet_std_mean": float(np.mean(spread))}


def lag1_columns(A, ok, cols):
    """Median over trials of the median per-column lag-1 correlation. Length-11 series."""
    if len(cols) == 0:
        return None
    s = A[:, :, cols]
    trial_med = []
    for i in range(len(s)):
        rs = []
        for j in range(s.shape[-1]):
            if not np.all(ok[i]):
                continue
            a, b = s[i, :-1, j], s[i, 1:, j]
            if np.std(a) < 1e-12 or np.std(b) < 1e-12:
                continue
            rs.append(float(np.corrcoef(a, b)[0, 1]))
        if rs:
            trial_med.append(float(np.median(rs)))
    if not trial_med:
        return None
    return float(np.median(trial_med))


def probes(g, data, Atr, oktr, Ate, okte):
    from ep_eeg.m14_probe import lda_scores
    out = {}
    for name, idx in (("pool", g["pools"]), ("column", g["cols"])):
        if idx is None or len(idx) == 0:
            continue
        idx = np.asarray(idx, int)
        try:
            out[name] = lda_scores(
                _trial_mean(Atr[:, :, idx], oktr), data["ytr"],
                _trial_mean(Ate[:, :, idx], okte), data["yte"])
        except Exception as exc:
            out[name] = {"error": str(exc)}
    return out


def confusion(y, pred):
    from sklearn.metrics import confusion_matrix
    return confusion_matrix(y, pred, labels=[0, 1, 2, 3]).tolist()


def _fit_shuffled(g, data, U, seed, step, log):
    from cadence.learning import LearningPhaseError
    X = data["Xtr"].reshape(-1, data["Xtr"].shape[-1])
    y = np.repeat(data["ytr"], M.N_SUB)
    rng = np.random.default_rng(14000 + seed)
    nb = len(X) // M.BATCH
    refused = 0
    times = []
    t0 = time.time()
    perm = None
    for u in range(U):
        if u % nb == 0:
            perm = rng.permutation(len(X))
        sl = perm[(u % nb) * M.BATCH:(u % nb + 1) * M.BATCH]
        t1 = time.time()
        try:
            step(g, X[sl], y[sl])
        except LearningPhaseError:
            refused += 1
        times.append(time.time() - t1)
        if u + 1 == 20:
            med = float(np.median(times))
            log(f"u=20 median_step={med:.3f}s refused={refused}")
            if med > STEP_LIMIT_S or refused > 10:
                return {"accepted": 20 - refused, "refused": refused, "crashed": True,
                        "median_step_s": med, "wall_s": time.time() - t0, "updates": 20}
        if (u + 1) % 50 == 0 or u + 1 == U:
            log(f"u={u + 1} refused={refused} t={time.time() - t0:.0f}")
    return {"accepted": U - refused, "refused": refused, "crashed": False,
            "median_step_s": float(np.median(times)), "wall_s": time.time() - t0, "updates": U}


def _fit_ordered(g, data, U, seed, log):
    from cadence.learning import LearningPhaseError
    X, y = data["Xtr"], data["ytr"]
    rng = np.random.default_rng(14000 + seed)
    nb = len(y) // TRIAL_BATCH
    refused = 0
    times = []
    t0 = time.time()
    perm = None
    for u in range(U):
        if u % nb == 0:
            perm = rng.permutation(len(y))
        sl = perm[(u % nb) * TRIAL_BATCH:(u % nb + 1) * TRIAL_BATCH]
        t1 = time.time()
        try:
            carry_step(g, X[sl], y[sl])
        except LearningPhaseError:
            refused += 1
        times.append(time.time() - t1)
        if u + 1 == 20:
            med = float(np.median(times))
            log(f"u=20 median_step={med:.3f}s refused={refused}")
            if med > STEP_LIMIT_S or refused > 10:
                return {"accepted": 20 - refused, "refused": refused, "crashed": True,
                        "median_step_s": med, "wall_s": time.time() - t0, "updates": 20}
        if (u + 1) % 50 == 0 or u + 1 == U:
            log(f"u={u + 1} refused={refused} t={time.time() - t0:.0f}")
    return {"accepted": U - refused, "refused": refused, "crashed": False,
            "median_step_s": float(np.median(times)), "wall_s": time.time() - t0, "updates": U}


def run_one(arm, subject, seed, U, kind="screen"):
    from ep_eeg.m13_common import env_info, now, sha, write_receipt
    seal = seal_or_stop()
    data = load_t(subject)
    g = prepare(arm, subject, seed)
    cert0 = certificate_now(g)
    W0 = M.front_matrix(g)
    log = lambda m, a=arm, s=subject: print(f"[{a} A{s:02d}] {m}", flush=True)
    t0 = time.time()
    if arm in ORDERED:
        train = _fit_ordered(g, data, U, seed, log)
    elif arm == "C":
        train = _fit_shuffled(g, data, U, seed, baseline_step, log)
    else:
        train = _fit_shuffled(g, data, U, seed, leak_step, log)
    wdir = OUT / "weights"
    wdir.mkdir(parents=True, exist_ok=True)
    wpath = wdir / f"{arm}_A{subject:02d}_s{seed}_U{U}.npz"
    M.save_weights(g, wpath)
    rec = {
        "stage": "M20E", "kind": kind, "arm": arm, "subject": subject, "seed": seed, "U": U,
        "split": "val", "alpha": float(g["alpha"]), "g_small": G_SMALL, "g_soft": G_SOFT,
        "tau_small": TAU_SMALL, "tau_big": TAU_BIG, "tau_env": TAU_ENV,
        "cert_init": cert0, "train": train, "crashed": bool(train["crashed"]),
        "symmetry_gap_end": symmetry_gap(g), "weights": str(wpath),
        "e_seal": seal, "finished": now(),
    }
    if train["crashed"]:
        rec["wall_s"] = time.time() - t0
        path = OUT / kind / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"
        write_receipt(path, rec)
        log(f"CRASH -> {path}")
        return rec
    s, Ate, okte = evaluate(g, data["Xte"], data["yte"], data["ytr"])
    pred = s.pop("pred")
    _, Atr, oktr = evaluate(g, data["Xtr"], data["ytr"], data["ytr"])
    Xb, yb = _batch32(data, subject)
    try:
        own, unit, ratios = ratio_against_unit(g, Xb, yb)
        diag_error = None
    except Exception as exc:
        own, unit, ratios, diag_error = None, None, None, str(exc)
        log(f"diagnostics failed: {exc}")
    cert_end = certificate_now(g)
    rec.update({
        "test": s, "pred": pred, "y": np.asarray(data["yte"]).tolist(),
        "confusion": confusion(data["yte"], pred),
        "outlet": outlet_margin(Ate[:, :, g["out"]], okte),
        "probes": probes(g, data, Atr, oktr, Ate, okte),
        "lag1_column": lag1_columns(Ate, okte, g["cols"]),
        "diag": own, "diag_error": diag_error,
        "diag_g1": None if unit is None else {
            "layers": unit["layers"], "hop_gain": unit["hop_gain"],
            "jacobian_cond_median": unit["jacobian_cond_median"]},
        "delta_ratio": ratios,
        "front": M.front_stats(g, W0),
        "cert_end": cert_end,
        "certified_end": bool(cert_end.get("certified")),
        "data_sha256": sha(data["Xtr"], data["Xte"]),
        "env": env_info(),
        "wall_s": time.time() - t0,
        "finished": now(),
    })
    path = OUT / kind / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"
    write_receipt(path, rec)
    log(f"DONE acc={s['acc']:.6f} kappa={s['kappa']:.6f} refused={train['refused']} -> {path}")
    _ledger(rec)
    return rec


def _ledger(rec):
    path = M.ROOT / "results.tsv"
    test = rec.get("test") or {}
    line = "\t".join([
        rec.get("env", {}).get("commit", "unknown"), "M20E", rec["arm"],
        f"{test.get('kappa', float('nan')):.6f}", f"{test.get('acc', float('nan')):.6f}",
        f"{test.get('settle_rate', float('nan')):.4f}", str(rec["seed"]),
        f"{rec.get('wall_s', float('nan')):.1f}",
        "crash" if rec.get("crashed") else "screen",
        f"A{rec['subject']:02d} U={rec['U']} {rec['kind']}",
    ])
    with path.open("a") as f:
        f.write(line + "\n")


def run_mech(subjects):
    """Block 0 at initialization. No parameter update."""
    from ep_eeg.m13_common import now, write_receipt
    seal_or_stop()
    out = OUT / "mech"
    for subject in subjects:
        data = load_t(subject)
        X, y = _batch32(data, subject)
        base = prepare("C", subject, 0)
        base_m = measure_batch(base, X, y)
        free_c = equilibrate_energy(base, M.drive(base, X), tol=M.TOL)
        sc = np.asarray(free_c.state.activation)
        for arm in ("stiff_local", "soft_front"):
            path = out / f"{arm}_A{subject:02d}_init.json"
            if path.exists():
                print("exists", path.name, flush=True)
                continue
            g = prepare(arm, subject, 0)
            own, unit, ratios = ratio_against_unit(g, X, y)
            free_a = equilibrate_energy(g, M.drive(g, X), tol=M.TOL)
            lid = layer_index(g)
            shift = {}
            sa = np.asarray(free_a.state.activation)
            for i, name in enumerate(NAMES):
                m = lid == i
                if np.any(m):
                    shift[name] = _med(np.median(np.abs(sa[:, m] - sc[:, m]), 0))
            cert = certificate_now(g)
            rec = {
                "stage": "M20E", "block": "mech", "arm": arm, "subject": subject, "seed": 0,
                "trained": False, "split": "train", "ratios_vs_g1": ratios, "shift_vs_C": shift,
                "diag": own, "diag_g1": {"layers": unit["layers"], "jacobian_cond_median": unit["jacobian_cond_median"],
                                         "hop_gain": unit["hop_gain"]},
                "C_jacobian_cond_median": base_m["jacobian_cond_median"],
                "C_layers": base_m["layers"], "C_hop_gain": base_m["hop_gain"],
                "certified": bool(cert.get("certified")), "cert": cert,
                "symmetry_gap": symmetry_gap(g), "finished": now(),
            }
            write_receipt(path, rec)
            print(f"mech {arm} A{subject:02d} front_ratio {ratios.get('front')} pool_ratio {ratios.get('pool')} "
                  f"shift_front {shift.get('front')} cond {own['jacobian_cond_median']}", flush=True)


def _load_json(path):
    import json
    return json.loads(path.read_text())


def screen_table(kind="screen", U=U_SCREEN, seed=0):
    rows = {}
    for arm in ARMS:
        rows[arm] = {}
        for subject in range(1, 10):
            path = OUT / kind / f"{arm}_A{subject:02d}_s{seed}_U{U}.json"
            if path.exists():
                rows[arm][subject] = _load_json(path)
    return rows


def _mean_acc(rows, subjects):
    vals = []
    for s in subjects:
        rec = rows.get(s)
        if not rec or rec.get("crashed") or "test" not in rec:
            return None
        vals.append(rec["test"]["acc"])
    return float(np.mean(vals))


def signature_ok(arm, rec, carry0_lag):
    if rec.get("crashed") or not rec.get("certified_end"):
        return False
    test = rec.get("test") or {}
    if test.get("settle_rate", 0) < 0.98:
        return False
    if rec["train"]["refused"] / max(rec["train"]["updates"], 1) > 0.02:
        return False
    r = rec.get("delta_ratio") or {}
    if arm == "soft_front":
        return _in(r.get("front"), 2.5, 10.0) and _in(r.get("pool"), 0.5, 2.0)
    if arm == "stiff_local":
        return _in(r.get("front"), 0.1, 0.4) and _in(r.get("pool"), 0.1, 0.4)
    if arm == "carry":
        if carry0_lag is None or rec.get("lag1_column") is None:
            return False
        return float(rec["lag1_column"]) - float(carry0_lag) >= 0.05
    return False


def _in(value, lo, hi):
    return value is not None and lo <= float(value) <= hi


def decide(kind="screen"):
    rows = screen_table(kind)
    c_mean = _mean_acc(rows.get("C", {}), SCREEN)
    report = {"C_mean_acc": c_mean, "promote": [], "arms": {}}
    if c_mean is None:
        report["error"] = "arm C screen is incomplete"
        return report
    for arm in ELIGIBLE:
        accs = []
        ok_sig = []
        details = []
        ready = True
        for subject in SCREEN:
            rec = rows.get(arm, {}).get(subject)
            if rec is None:
                ready = False
                break
            if rec.get("crashed") or "test" not in rec:
                accs.append(None)
                details.append({"subject": subject, "crashed": True})
                continue
            accs.append(rec["test"]["acc"])
            c0 = rows.get("carry0", {}).get(subject, {})
            sig = signature_ok(arm, rec, c0.get("lag1_column"))
            ok_sig.append(sig)
            details.append({"subject": subject, "acc": rec["test"]["acc"], "kappa": rec["test"]["kappa"],
                            "signature": sig, "delta_ratio": rec.get("delta_ratio"),
                            "lag1": rec.get("lag1_column"), "settle": rec["test"]["settle_rate"],
                            "refused": rec["train"]["refused"]})
        if not ready or any(a is None for a in accs):
            report["arms"][arm] = {"ready": ready, "promote": False, "details": details}
            continue
        mean = float(np.mean(accs))
        promote = mean >= c_mean + 0.03 and all(ok_sig)
        report["arms"][arm] = {"ready": True, "mean_acc": mean, "margin": mean - c_mean,
                               "promote": promote, "details": details}
        if promote:
            report["promote"].append(arm)
    return report


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("mech")
    m.add_argument("--subjects", nargs="+", type=int, default=list(SCREEN))
    s = sub.add_parser("screen")
    s.add_argument("--arm", required=True, choices=ARMS)
    s.add_argument("--subject", type=int, required=True)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--U", type=int, default=U_SCREEN)
    c = sub.add_parser("confirm")
    c.add_argument("--arm", required=True, choices=ARMS)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--U", type=int, default=U_SCREEN)
    sub.add_parser("decide")
    a = ap.parse_args(argv)
    if a.cmd == "mech":
        run_mech(a.subjects)
    elif a.cmd == "screen":
        run_one(a.arm, a.subject, a.seed, a.U, kind="screen")
    elif a.cmd == "confirm":
        have = screen_table("screen", a.U, a.seed).get(a.arm, {})
        for subject in range(1, 10):
            if subject in have and not have[subject].get("crashed"):
                print(f"reuse screen {a.arm} A{subject:02d}", flush=True)
                continue
            run_one(a.arm, subject, a.seed, a.U, kind="confirm")
    elif a.cmd == "decide":
        import json
        print(json.dumps(decide(), indent=2, default=str))


if __name__ == "__main__":
    main()
