"""M20F Big Lake / Small Lake equilibrium propagation.

Fast phase, frozen leak. The centred contrast is the gradient of the free-phase
cross-entropy. Derivation for a term whose energy partial is dE/dθ: the
parameter gradient of the cost is

    dC/dθ = (1 / (2 β)) [ dE/dθ(s+) - dE/dθ(s-) ]

with s+ the equilibrium of E + β C and s- the equilibrium of E - β C.
Bilinear synapses enter as -s_a^T W s_b, so dE/dW = -s_a s_b.
Dale inhibition is the penalty Ψ whose partial is +s_I s_E (E excites I,
I inhibits E, magnitudes transposed). The four readout cells are Big Lake
pyramidal cells, not an extra stage: a separate outlet hop cannot carry a
non-vanishing backward gain under a symmetric row-mass bound.

Nothing here reads an E session.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

NL = 22
N_BIG = 16
N_READ = 4
N_IBIG = 8
P = 32
N_SUB = 11
SUB_STARTS = [int(round(k * 15.625)) for k in range(N_SUB)]

BETA = 0.04
TEMP = 0.01
ETA = 0.05
ETA_BIAS = 0.005
DT = 0.25
TRAIN_TOL = 3e-3
EVAL_TOL = 1e-5
TRAIN_BUDGET = 500
EVAL_BUDGET = 800
OUTER = 3
ELL_I = 1.0
SIGMA2 = 1.0
GAMMA = 4.0
LIP = 0.5

# Incoming mass L * sum |W| at leak 1. Big-lake rows: cross + recurrence + I.
BUDGET = {"cross": 0.55, "big": 0.15, "A_small": 0.25, "A_big": 0.15}
G_FRONT = 2.0

SIGMA_STAR = 0.12
MU_STAR = 0.20
EMA = 0.95
ALPHA_LO, ALPHA_HI = 0.92, 1.08
ETA_H = 0.02
LAMBDA_STAR = 0.80
LAMBDA_HI = 0.88
LAMBDA_HARD = 0.97
G_UP, G_DOWN = 1.06, 0.94

# Arm C, η=0.3, U=500, seed 0. reports/M17.md §2 and reports/M18.md §3.
C_ACC_SCREEN = {1: 0.448, 3: 0.323, 8: 0.594}
C_ACC_MEAN = float(np.mean(list(C_ACC_SCREEN.values())))
ACC_FLOOR = C_ACC_MEAN - 0.02
STD_FLOOR = 0.02
NUDGE_FLOOR = 0.05

ARMS = {
    "scaffold": {"divisive": False, "homeo": False},
    "ei_homeo": {"divisive": False, "homeo": True},
    "divisive": {"divisive": True, "homeo": False},
    "critical": {"divisive": True, "homeo": True},
}


def rho(v):
    a = np.tanh(np.asarray(v, np.float64) / 2.0)
    return np.where(v >= 0.0, a, 0.1 * a)


def rho_prime(v):
    a = np.tanh(np.asarray(v, np.float64) / 2.0)
    sech2 = 1.0 - a * a
    return np.where(v >= 0.0, 0.5 * sech2, 0.05 * sech2)


def windows(seg):
    """(n, 22, 750) frozen-layer EEG -> (n, 11, 32, 22), same cuts as M14."""
    from scipy.signal import resample_poly
    x = resample_poly(np.asarray(seg, np.float64), 1, 4, axis=-1)
    w = np.stack([x[:, :, s:s + P] for s in SUB_STARTS], axis=1)
    return np.ascontiguousarray(np.transpose(w, (0, 1, 3, 2)))


def _scale_matrix(m, budget):
    m = np.asarray(m, np.float64)
    row = LIP * np.abs(m).sum(axis=1)
    col = LIP * np.abs(m).sum(axis=0)
    peak = float(max(row.max(initial=0.0), col.max(initial=0.0), 1e-12))
    return m * (budget / peak)


def _sym(m):
    return 0.5 * (m + m.T)


@dataclass
class Net:
    W_front: np.ndarray
    W_cross: np.ndarray
    W_big: np.ndarray
    A_small: np.ndarray
    A_big: np.ndarray
    b_s: np.ndarray
    b_b: np.ndarray
    b_is: np.ndarray
    b_ib: np.ndarray
    n_read: int
    divisive: bool
    homeo: bool
    ema_mean: np.ndarray | None = None
    ema_var: np.ndarray | None = None
    W_front0: np.ndarray | None = None

    @property
    def ns(self):
        return int(self.W_cross.shape[0])

    @property
    def nb(self):
        return int(self.W_cross.shape[1])

    @property
    def ni(self):
        return int(self.A_big.shape[0])

    def clone(self):
        def c(a):
            return None if a is None else np.array(a, dtype=np.float64, copy=True)
        return Net(
            c(self.W_front), c(self.W_cross), c(self.W_big), c(self.A_small), c(self.A_big),
            c(self.b_s), c(self.b_b), c(self.b_is), c(self.b_ib), int(self.n_read),
            self.divisive, self.homeo, c(self.ema_mean), c(self.ema_var), c(self.W_front0))


def build(rng, *, ns=NL, nb=N_BIG, ni=N_IBIG, n_read=N_READ, divisive=False, homeo=False, g_front=G_FRONT):
    """Long-range cross weights start nonnegative. Big-lake recurrence is signed and symmetric."""
    if n_read > nb:
        raise ValueError("readout cells are a subset of the big lake")
    rng = np.random.default_rng(rng) if not isinstance(rng, np.random.Generator) else rng
    car = np.eye(ns) - np.ones((ns, ns)) / ns
    W_front = g_front * car
    W_cross = _scale_matrix(np.abs(rng.normal(size=(ns, nb))), BUDGET["cross"])
    raw = rng.normal(0.0, 1.0 / np.sqrt(nb), size=(nb, nb))
    W_big = _scale_matrix(_sym(raw), BUDGET["big"])
    A_small = np.full(ns, BUDGET["A_small"] / LIP)
    A_big = _scale_matrix(np.abs(rng.normal(size=(ni, nb))), BUDGET["A_big"])
    z = lambda n: np.zeros(n, np.float64)
    return Net(
        W_front, W_cross, W_big, A_small, A_big, z(ns), z(nb), z(ns), z(ni),
        int(n_read), bool(divisive), bool(homeo), W_front0=np.array(W_front, copy=True))


def drive_from_front(net, x):
    """x (B, T, C) -> drive (B, C) and ψ'(u), the local factor in the spatial-filter gradient."""
    u = np.einsum("cd,btd->btc", net.W_front, x)
    th = np.tanh(u / 2.0)
    psi = th * th
    g_u = th * (1.0 - psi)
    return psi.mean(axis=1), g_u


def _softmax_grad(s_read, y, temp):
    z = (s_read - s_read.max(axis=1, keepdims=True)) / temp
    e = np.exp(z)
    p = e / e.sum(axis=1, keepdims=True)
    oh = np.zeros_like(p)
    oh[np.arange(len(y)), y] = 1.0
    dL = (p - oh) / temp
    loss = float(-np.log(np.maximum(p[np.arange(len(y)), y], 1e-12)).mean())
    return dL, loss


def _inhibit(net, s_s, s_b):
    v_is = (net.A_small * s_s + net.b_is) / ELL_I
    v_ib = (s_b @ net.A_big.T + net.b_ib) / ELL_I
    return rho(v_is), rho(v_ib), v_is, v_ib


def _leaks(net, s_is, s_ib):
    b = s_is.shape[0]
    if not net.divisive:
        return np.ones((b, net.ns)), np.ones((b, net.nb))
    pool = s_ib.mean(axis=1, keepdims=True)
    ell_s = SIGMA2 + GAMMA * s_is
    ell_b = np.broadcast_to(SIGMA2 + GAMMA * pool, (b, net.nb)).copy()
    return ell_s, ell_b


def _rhs(net, s_s, s_b, s_is, s_ib, drive, nudge_read):
    rhs_s = s_b @ net.W_cross.T - net.A_small * s_is + net.b_s + drive
    rhs_b = s_b @ net.W_big + s_s @ net.W_cross - s_ib @ net.A_big + net.b_b
    if nudge_read is not None:
        rhs_b = rhs_b.copy()
        rhs_b[:, :net.n_read] -= nudge_read
    return rhs_s, rhs_b


def _state(net, v_s, v_b, ell, y, temp, beta_signed, drive):
    s_s, s_b = rho(v_s), rho(v_b)
    s_is, s_ib, v_is, v_ib = _inhibit(net, s_s, s_b)
    nudge = None
    if beta_signed != 0.0:
        nudge = beta_signed * _softmax_grad(s_b[:, :net.n_read], y, temp)[0]
    rhs_s, rhs_b = _rhs(net, s_s, s_b, s_is, s_ib, drive, nudge)
    per = np.maximum(np.max(np.abs(ell[0] * v_s - rhs_s), 1), np.max(np.abs(ell[1] * v_b - rhs_b), 1))
    _, loss = _softmax_grad(s_b[:, :net.n_read], y, temp)
    return {
        "v_s": v_s, "v_b": v_b, "s_s": s_s, "s_b": s_b, "s_o": s_b[:, :net.n_read],
        "s_is": s_is, "s_ib": s_ib, "v_is": v_is, "v_ib": v_ib,
        "ell": ell, "ok": per < 0.0, "residual": float(np.max(per)) if len(per) else 0.0,
        "loss": loss, "per": per,
    }


def _inner(net, drive, y, beta_signed, ell, tol, budget, temp):
    """Damped fixed-point iteration. The step halves when the residual stalls.

    A cross-entropy nudge at temperature 0.01 is locally steep. Halving the
    step keeps those samples on the gradient flow instead of a limit cycle.
    """
    b = drive.shape[0]
    v_s = np.zeros((b, net.ns))
    v_b = np.zeros((b, net.nb))
    ell_s, ell_b = ell
    dt = DT
    best = np.inf
    stall = 0
    for _ in range(budget):
        s_s, s_b = rho(v_s), rho(v_b)
        s_is, s_ib, _, _ = _inhibit(net, s_s, s_b)
        nudge = None
        if beta_signed != 0.0:
            nudge = beta_signed * _softmax_grad(s_b[:, :net.n_read], y, temp)[0]
        rhs_s, rhs_b = _rhs(net, s_s, s_b, s_is, s_ib, drive, nudge)
        r_s = -ell_s * v_s + rhs_s
        r_b = -ell_b * v_b + rhs_b
        residual = float(max(np.max(np.abs(r_s)), np.max(np.abs(r_b))))
        if not np.isfinite(residual):
            break
        if residual < tol:
            break
        if residual < best * 0.999:
            best = residual
            stall = 0
        else:
            stall += 1
            if stall >= 25:
                dt = max(dt * 0.5, 0.01)
                stall = 0
        v_s = v_s + dt * r_s
        v_b = v_b + dt * r_b
    st = _state(net, v_s, v_b, ell, y, temp, beta_signed, drive)
    st["ok"] = st["per"] < tol
    return st


def settle(net, drive, y, beta_signed=0.0, *, ell_frozen=None, tol=TRAIN_TOL, budget=TRAIN_BUDGET, temp=TEMP):
    """Fixed point at a frozen leak. Divisive free phases retune the leak, then solve once more."""
    y = np.asarray(y, np.int64)
    b = drive.shape[0]
    if ell_frozen is not None:
        return _inner(net, drive, y, beta_signed, ell_frozen, tol, budget, temp)
    if not net.divisive:
        return _inner(net, drive, y, beta_signed, (np.ones((b, net.ns)), np.ones((b, net.nb))), tol, budget, temp)
    ell = (np.full((b, net.ns), SIGMA2), np.full((b, net.nb), SIGMA2))
    for _ in range(OUTER):
        state = _inner(net, drive, y, beta_signed, ell, tol, budget, temp)
        new = _leaks(net, state["s_is"], state["s_ib"])
        shift = max(float(np.max(np.abs(new[0] - ell[0]))), float(np.max(np.abs(new[1] - ell[1]))))
        ell = new
        if shift < 1e-4:
            break
    return _inner(net, drive, y, beta_signed, ell, tol, budget, temp)


def free_loss(net, drive, y, tol=1e-8, budget=2000, temp=TEMP):
    st = settle(net, drive, y, 0.0, tol=tol, budget=budget, temp=temp)
    return st["loss"], st


def _mean_outer(sp, sq):
    return np.einsum("bi,bj->ij", sp, sq) / sp.shape[0]


def bilinear_descent_grad(s_plus_row, s_plus_col, s_minus_row, s_minus_col, beta):
    """dC/dW for energy -s_row^T W s_col."""
    plus = _mean_outer(s_plus_row, s_plus_col)
    minus = _mean_outer(s_minus_row, s_minus_col)
    return (minus - plus) / (2.0 * beta)


def symmetric_quadratic_grad(s_plus, s_minus, beta):
    """dC/dW for -1/2 s^T W s. Off-diagonal matches the bilinear term; the diagonal keeps the 1/2."""
    g = bilinear_descent_grad(s_plus, s_plus, s_minus, s_minus, beta)
    g = _sym(g)
    g[np.diag_indices_from(g)] *= 0.5
    return g


def contrast_grads(net, plus, minus, x, g_u, beta=BETA):
    b = beta
    g = {
        "W_cross": bilinear_descent_grad(plus["s_s"], plus["s_b"], minus["s_s"], minus["s_b"], b),
        "W_big": symmetric_quadratic_grad(plus["s_b"], minus["s_b"], b),
        "A_small": ((plus["s_is"] * plus["s_s"]).mean(0) - (minus["s_is"] * minus["s_s"]).mean(0)) / (2.0 * b),
        "A_big": (_mean_outer(plus["s_ib"], plus["s_b"]) - _mean_outer(minus["s_ib"], minus["s_b"])) / (2.0 * b),
        "b_s": (minus["s_s"] - plus["s_s"]).mean(0) / (2.0 * b),
        "b_b": (minus["s_b"] - plus["s_b"]).mean(0) / (2.0 * b),
        "b_is": (plus["s_is"] - minus["s_is"]).mean(0) / (2.0 * b),
        "b_ib": (plus["s_ib"] - minus["s_ib"]).mean(0) / (2.0 * b),
    }
    d_dd = (minus["s_s"] - plus["s_s"]) / (2.0 * b)
    local = np.einsum("btc,btk->bck", g_u, x) / x.shape[1]
    g["W_front"] = np.einsum("bc,bck->ck", d_dd, local) / x.shape[0]
    return g


def apply_grads(net, g, eta=ETA, eta_bias=ETA_BIAS, eta_front=None):
    if eta_front is None:
        eta_front = eta
    net.W_front = net.W_front - eta_front * g["W_front"]
    net.W_cross = net.W_cross - eta * g["W_cross"]
    net.W_big = _sym(net.W_big - eta * g["W_big"])
    net.A_small = np.maximum(net.A_small - eta * g["A_small"], 0.0)
    net.A_big = np.maximum(net.A_big - eta * g["A_big"], 0.0)
    net.b_s = net.b_s - eta_bias * g["b_s"]
    net.b_b = net.b_b - eta_bias * g["b_b"]
    net.b_is = net.b_is - eta_bias * g["b_is"]
    net.b_ib = net.b_ib - eta_bias * g["b_ib"]


def jacobian_batch(net, state):
    """Spectral radius of diag(1/ℓ) (∂rhs/∂s) diag(ρ') at each sample."""
    v_s, v_b = state["v_s"], state["v_b"]
    ell_s, ell_b = state["ell"]
    b = v_s.shape[0]
    ns, nb = net.ns, net.nb
    n = ns + nb
    sp, bp = rho_prime(v_s), rho_prime(v_b)
    d_is = rho_prime(state["v_is"]) * net.A_small / ELL_I
    d_ib = (rho_prime(state["v_ib"]) / ELL_I)[:, :, None] * net.A_big[None, :, :]
    M = np.zeros((b, n, n))
    diag = np.arange(ns)
    M[:, diag, diag] = -net.A_small * d_is
    M[:, 0:ns, ns:] = net.W_cross
    M[:, ns:, 0:ns] = net.W_cross.T
    M[:, ns:, ns:] = net.W_big[None, :, :] - np.matmul(net.A_big.T[None, :, :], d_ib)
    rp = np.concatenate([sp, bp], axis=1)
    ell = np.concatenate([ell_s, ell_b], axis=1)
    J = M * rp[:, None, :] / ell[:, :, None]
    ev = np.linalg.eigvals(J)
    rad = np.max(np.abs(ev), axis=1).real
    abs_row = np.max(np.sum(np.abs(J), axis=2), axis=1)
    return rad, abs_row


def _activity_vector(state):
    return np.concatenate([state["s_s"], state["s_b"], state["s_is"], state["s_ib"]], axis=1)


def _slices(net):
    ns, nb, ni = net.ns, net.nb, net.ni
    return {
        "s": slice(0, ns),
        "b": slice(ns, ns + nb),
        "is": slice(ns + nb, ns + nb + ns),
        "ib": slice(ns + nb + ns, ns + nb + ns + ni),
    }


def observe_ema(net, state):
    act = _activity_vector(state)
    mean = act.mean(axis=0)
    var = ((act - mean) ** 2).mean(axis=0)
    if net.ema_mean is None:
        net.ema_mean, net.ema_var = mean, var
    else:
        net.ema_mean = EMA * net.ema_mean + (1.0 - EMA) * mean
        net.ema_var = EMA * net.ema_var + (1.0 - EMA) * var


def apply_homeostasis(net, state, rad):
    """Symmetric scaling, bias setpoint on non-readout cells, multiplicative critical gain.

    Readout biases are not pulled to a common mean: that would flatten the margin.
    """
    observe_ema(net, state)
    std = np.sqrt(np.maximum(net.ema_var, 0.0))
    alpha = np.clip(SIGMA_STAR / np.maximum(std, 1e-8), ALPHA_LO, ALPHA_HI)
    part = _slices(net)
    a_s, a_b = alpha[part["s"]], alpha[part["b"]]
    a_is, a_ib = alpha[part["is"]], alpha[part["ib"]]
    net.W_cross *= np.sqrt(a_s)[:, None] * np.sqrt(a_b)[None, :]
    net.W_big *= np.sqrt(a_b)[:, None] * np.sqrt(a_b)[None, :]
    net.W_big = _sym(net.W_big)
    net.A_small *= np.sqrt(np.maximum(a_s * a_is, 0.0))
    net.A_big *= np.sqrt(a_ib)[:, None] * np.sqrt(a_b)[None, :]
    hid = slice(net.n_read, net.nb)
    net.b_s = net.b_s + ETA_H * (MU_STAR - net.ema_mean[part["s"]])
    net.b_b[hid] = net.b_b[hid] + ETA_H * (MU_STAR - net.ema_mean[part["b"]][hid])
    net.b_is = net.b_is + ETA_H * (MU_STAR - net.ema_mean[part["is"]])
    net.b_ib = net.b_ib + ETA_H * (MU_STAR - net.ema_mean[part["ib"]])
    lam_med = float(np.median(rad))
    lam_max = float(np.max(rad))
    if not np.isfinite(lam_med):
        g = 1.0
    elif lam_max > LAMBDA_HARD:
        g = LAMBDA_HARD / lam_max
    elif lam_med < LAMBDA_STAR:
        g = float(np.clip(np.sqrt(LAMBDA_STAR / max(lam_med, 1e-4)), 1.0, G_UP))
    elif lam_med > LAMBDA_HI:
        g = float(np.clip(np.sqrt(LAMBDA_STAR / lam_med), G_DOWN, 1.0))
    else:
        g = 1.0
    net.W_cross *= g
    net.W_big = _sym(net.W_big * g)
    net.A_small *= g
    net.A_big *= g
    return {"lambda_med": lam_med, "lambda_max": lam_max, "gain": float(g)}


def phases(net, x, y, *, tol=TRAIN_TOL, budget=TRAIN_BUDGET, beta=BETA, temp=TEMP):
    drive, g_u = drive_from_front(net, x)
    free = settle(net, drive, y, 0.0, tol=tol, budget=budget, temp=temp)
    plus = settle(net, drive, y, beta, ell_frozen=free["ell"], tol=tol, budget=budget, temp=temp)
    minus = settle(net, drive, y, -beta, ell_frozen=free["ell"], tol=tol, budget=budget, temp=temp)
    ok = bool(np.all(free["ok"] & plus["ok"] & minus["ok"]))
    return free, plus, minus, drive, g_u, ok


def _subset_state(state, mask):
    out = {}
    n = len(mask)
    for key, value in state.items():
        if key == "ell":
            out[key] = tuple(part[mask] for part in value)
        elif isinstance(value, np.ndarray) and value.shape[:1] == (n,):
            out[key] = value[mask]
        else:
            out[key] = value
    return out


def ep_step(net, x, y, *, eta=ETA, eta_bias=ETA_BIAS, tol=TRAIN_TOL, budget=TRAIN_BUDGET, beta=BETA, temp=TEMP):
    """One centred step. Samples whose three phases all settle contribute; below half, refuse."""
    free, plus, minus, drive, g_u, ok = phases(net, x, y, tol=tol, budget=budget, beta=beta, temp=temp)
    info = {"accepted": False, "free_residual": free["residual"], "kept": 0}
    if plus is None:
        return info
    mask = free["ok"] & plus["ok"] & minus["ok"]
    info["kept"] = int(mask.sum())
    if mask.mean() < 0.5:
        return info
    grads = contrast_grads(net, _subset_state(plus, mask), _subset_state(minus, mask), x[mask], g_u[mask], beta=beta)
    rad = None
    free_k = _subset_state(free, mask)
    if net.homeo:
        rad, _ = jacobian_batch(net, free_k)
    apply_grads(net, grads, eta=eta, eta_bias=eta_bias)
    if net.homeo:
        info["homeo"] = apply_homeostasis(net, free_k, rad)
    info["accepted"] = True
    info["loss"] = free_k["loss"]
    return info


def step_drive(net, drive, y, *, eta=ETA, eta_bias=ETA_BIAS, tol=1e-8, budget=2000, beta=BETA, temp=TEMP):
    """EP step at a given drive. The spatial filter is left untouched."""
    free = settle(net, drive, y, 0.0, tol=tol, budget=budget, temp=temp)
    plus = settle(net, drive, y, beta, ell_frozen=free["ell"], tol=tol, budget=budget, temp=temp)
    minus = settle(net, drive, y, -beta, ell_frozen=free["ell"], tol=tol, budget=budget, temp=temp)
    b, t = drive.shape[0], 1
    x = np.zeros((b, t, net.ns))
    g_u = np.zeros_like(x)
    saved = net.W_front.copy()
    grads = contrast_grads(net, plus, minus, x, g_u, beta=beta)
    apply_grads(net, grads, eta=eta, eta_bias=eta_bias)
    net.W_front = saved
    return free


def layer_std_median(act):
    sd = np.asarray(act, float).reshape(-1, np.asarray(act).shape[-1]).std(axis=0)
    return float(np.median(sd))


def outlet_margin(act, ok, y):
    w = np.asarray(ok, float)[..., None]
    tm = (act * w).sum(1) / np.maximum(w.sum(1), 1.0)
    y = np.asarray(y, np.int64)
    correct = tm[np.arange(len(y)), y]
    rival = tm.copy()
    rival[np.arange(len(y)), y] = -np.inf
    margin = correct - rival.max(1)
    return float(margin.mean()), float(np.median(margin))


def _med_abs(delta):
    return float(np.median(np.mean(np.abs(delta), axis=0)))


def nudge_report(net, x, y, beta=BETA, tol=TRAIN_TOL, budget=TRAIN_BUDGET, temp=TEMP):
    free, plus, minus, drive, g_u, ok = phases(net, x, y, tol=tol, budget=budget, beta=beta, temp=temp)
    if plus is None or free is None:
        return {"ok": False, "residual": None if free is None else free["residual"]}
    mask = free["ok"] & plus["ok"] & minus["ok"]
    if mask.mean() < 0.5:
        return {"ok": False, "residual": free["residual"], "kept": int(mask.sum())}
    if not np.all(mask):
        free, plus, minus = _subset_state(free, mask), _subset_state(plus, mask), _subset_state(minus, mask)
    d_s = _med_abs(plus["s_s"] - minus["s_s"])
    d_b = _med_abs(plus["s_b"] - minus["s_b"])
    d_o = _med_abs(plus["s_o"] - minus["s_o"])
    ratio = float(d_s / d_o) if d_o > 0 else 0.0
    rp_s = np.mean(rho_prime(free["v_s"]) / free["ell"][0], axis=0)
    gain_big_to_small = float(np.median(rp_s * np.abs(net.W_cross).sum(1)))
    rad, abs_row = jacobian_batch(net, free)
    return {
        "ok": True,
        "abs_delta": {"small_e": d_s, "big_e": d_b, "outlet": d_o},
        "nudge_ratio": ratio,
        "hop_gain_big_to_small": gain_big_to_small,
        "lambda_med": float(np.median(rad)),
        "lambda_max": float(np.max(rad)),
        "abs_row_max": float(np.max(abs_row)),
        "activity_std": {
            "small_e": layer_std_median(free["s_s"]),
            "big_e": layer_std_median(free["s_b"]),
            "outlet": layer_std_median(free["s_o"]),
            "small_i": layer_std_median(free["s_is"]),
            "big_i": layer_std_median(free["s_ib"]),
        },
    }


def eta_scale_factor(median_rel, lo=1e-4, hi=3e-2, target=1e-3):
    median_rel = float(median_rel)
    if not np.isfinite(median_rel) or median_rel <= 0.0:
        return 1.0
    if lo <= median_rel <= hi:
        return 1.0
    return float(np.clip(target / median_rel, 0.1, 10.0))


def promote(records):
    rows = list(records)
    if len(rows) != 3:
        raise ValueError("the screen gate is exactly the three subjects")
    std_med = float(np.median([r["std_floor"] for r in rows]))
    nudge_med = float(np.median([r["nudge_ratio"] for r in rows]))
    margin_med = float(np.median([r["margin"] for r in rows]))
    acc_mean = float(np.mean([r["acc"] for r in rows]))
    gates = {
        "std": bool(std_med >= STD_FLOOR),
        "nudge": bool(nudge_med >= NUDGE_FLOOR),
        "margin": bool(margin_med > 0.0),
        "acc": bool(acc_mean >= ACC_FLOOR - 1e-12),
    }
    return {
        "promote": bool(all(gates.values())),
        "gates": gates,
        "std_median": std_med,
        "nudge_median": nudge_med,
        "margin_median": margin_med,
        "acc_mean": acc_mean,
        "acc_floor": ACC_FLOOR,
        "c_acc_mean": C_ACC_MEAN,
    }
