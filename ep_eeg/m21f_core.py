"""M21F: Dale inhibition that does not cancel the readout, plus a variance setpoint.

The fast phase is the M20F energy. Big-lake inhibition is a function of the
integrator cells only, so the four readout cells are not in that subtractive
null. A slow multiplicative setpoint acts on readout synapses alone. There is
no spectral-radius controller and no gamma=4 shunt.

Nothing here reads an E session.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ep_eeg.m20f_core import (
    bilinear_descent_grad,
    drive_from_front,
    rho,
    rho_prime,
    symmetric_quadratic_grad,
    windows,
)
from ep_eeg.m20f_core import _sym

NL = 22
N_INT = 12
N_READ = 4
N_BIG = N_INT + N_READ
N_IBIG = 8
N_LAKES = 3
N_PER_LAKE = 4
P = 32
N_SUB = 11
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
LIP = 0.5
FREE_CAP = 0.90
SENSE_CAP = 8.0
V_RMS = 1.0
BRIDGE_OFF = 0.02
G_FRONT = 2.0
SIGMA_STAR = 0.12
EMA = 0.95
ALPHA_LO, ALPHA_HI = 0.92, 1.08
GAMMA_MILD = 1.0

# Published same-U arm C, seed 0. M20D preregistration, unrounded grid row.
C_U500 = {
    1: 0.4479166666666667, 2: 0.25, 3: 0.3229166666666667, 4: 0.25, 5: 0.25,
    6: 0.2604166666666667, 7: 0.25, 8: 0.59375, 9: 0.4375,
}
C_SCREEN_MEAN = float(np.mean([C_U500[s] for s in (1, 3, 8)]))
# spatial_hier screen, receipts/M20D/screen, seed 0, U=500.
SPATIAL_HIER_SCREEN = {
    1: 0.4583333333333333, 3: 0.46875, 8: 0.5833333333333334,
}
SPATIAL_HIER_MEAN = float(np.mean(list(SPATIAL_HIER_SCREEN.values())))
PROMOTE_ACC = 0.485

# Same anatomical partition as M20D. Indices into the 22 IV-2a leads.
LAKES = (
    ("left", (1, 2, 6, 7, 8, 13, 14)),
    ("right", (4, 5, 10, 11, 12, 16, 17)),
    ("mid", (0, 3, 9, 15, 18, 19, 20, 21)),
)

ARMS = {
    "dale_readout_setpoint": {"kind": "channel", "gamma": 0.0},
    "dale_positive_drive_bridge": {"kind": "bridge", "gamma": 0.0},
    "dale_mild_shunt": {"kind": "bridge", "gamma": GAMMA_MILD},
}


@dataclass
class Net:
    kind: str
    gamma: float
    learn_front: bool
    learn_sr: bool
    W_front: np.ndarray | None
    P: np.ndarray | None
    W_si: np.ndarray
    W_sr: np.ndarray
    W_ss: np.ndarray
    ss_mask: np.ndarray
    W_big: np.ndarray
    A_small: np.ndarray
    A_big: np.ndarray
    b_s: np.ndarray
    b_i: np.ndarray
    b_r: np.ndarray
    b_is: np.ndarray
    b_ib: np.ndarray
    lake_of: np.ndarray | None = None
    ema_mean: np.ndarray | None = None
    ema_var: np.ndarray | None = None
    W_front0: np.ndarray | None = None

    @property
    def ns(self):
        return int(self.W_si.shape[0])

    @property
    def n_int(self):
        return int(self.W_si.shape[1])

    @property
    def n_read(self):
        return int(self.W_sr.shape[1])

    @property
    def ni(self):
        return int(self.A_big.shape[0])

    def clone(self):
        def c(a):
            return None if a is None else np.array(a, dtype=np.float64, copy=True)
        return Net(
            self.kind, float(self.gamma), self.learn_front, self.learn_sr,
            c(self.W_front), c(self.P), c(self.W_si), c(self.W_sr), c(self.W_ss),
            c(self.ss_mask), c(self.W_big), c(self.A_small), c(self.A_big),
            c(self.b_s), c(self.b_i), c(self.b_r), c(self.b_is), c(self.b_ib),
            None if self.lake_of is None else np.array(self.lake_of, copy=True),
            c(self.ema_mean), c(self.ema_var), c(self.W_front0))


def _scale_matrix(m, budget):
    m = np.asarray(m, np.float64)
    row = LIP * np.abs(m).sum(1)
    col = LIP * np.abs(m).sum(0)
    peak = float(max(row.max(initial=0.0), col.max(initial=0.0), 1e-12))
    return m * (budget / peak)


def _zeros(n):
    return np.zeros(n, np.float64)


def _lake_mask(ns, per):
    mask = np.zeros((ns, ns), np.float64)
    if per <= 0:
        return mask
    for start in range(0, ns, per):
        sl = slice(start, min(ns, start + per))
        mask[sl, sl] = 1.0
    np.fill_diagonal(mask, 0.0)
    return mask


def build(rng, arm, *, ns=None, n_int=N_INT, n_read=N_READ, ni=N_IBIG):
    if arm not in ARMS:
        raise ValueError(arm)
    spec = ARMS[arm]
    rng = np.random.default_rng(rng) if not isinstance(rng, np.random.Generator) else rng
    kind, gamma = spec["kind"], float(spec["gamma"])
    if kind == "channel":
        if ns is None:
            ns = NL
        learn_front, learn_sr, local = True, True, False
        car = np.eye(ns) - np.ones((ns, ns)) / ns
        W_front = G_FRONT * car
        full = _scale_matrix(np.abs(rng.normal(size=(ns, n_read + n_int))), 0.55)
        W_sr = full[:, :n_read]
        W_si = full[:, n_read:]
        W_ss = np.zeros((ns, ns))
        ss_mask = np.zeros((ns, ns))
        P = None
        lake_of = None
    elif kind == "bridge":
        ns = N_LAKES * N_PER_LAKE if ns is None else ns
        if ns != n_int:
            raise ValueError("the diagonal bridge needs one integrator per small-lake cell")
        learn_front, learn_sr, local = False, False, True
        W_front = None
        P = np.zeros((ns, NL))
        # Filled properly for the real 12-neuron lake. Tests pass a matrix later.
        if ns == N_LAKES * N_PER_LAKE:
            for li, (_name, chs) in enumerate(LAKES):
                block = rng.uniform(0.5, 1.5, size=(N_PER_LAKE, len(chs)))
                rows = slice(li * N_PER_LAKE, (li + 1) * N_PER_LAKE)
                P[rows, list(chs)] = block
        W_si = np.zeros((ns, n_int))
        for i in range(ns):
            for j in range(n_int):
                if i == j:
                    W_si[i, j] = 1.0
                else:
                    W_si[i, j] = BRIDGE_OFF * (1.0 if rng.random() < 0.5 else -1.0)
        W_si = _scale_matrix(W_si, 0.40)
        W_sr = np.zeros((ns, n_read))
        W_ss = np.zeros((ns, ns))
        ss_mask = _lake_mask(ns, N_PER_LAKE if ns == N_LAKES * N_PER_LAKE else max(ns, 1))
        for a, b in zip(*np.where(np.triu(ss_mask, 1) > 0)):
            sign = 1.0 if rng.random() < 0.5 else -1.0
            W_ss[a, b] = W_ss[b, a] = sign
        if np.any(ss_mask):
            W_ss = _scale_masked(W_ss, ss_mask, 0.30)
        lake_of = np.repeat(np.arange(N_LAKES), N_PER_LAKE) if ns == 12 else None
    else:
        raise ValueError(kind)
    raw = rng.normal(size=(n_read + n_int, n_read + n_int))
    W_big = _scale_matrix(_sym(raw), 0.15)
    A_small = np.full(ns, 0.25 / LIP)
    A_big = _scale_matrix(np.abs(rng.normal(size=(ni, n_int))), 0.15)
    net = Net(
        kind, gamma, learn_front, learn_sr, W_front, P, W_si, W_sr, W_ss, ss_mask, W_big,
        A_small, A_big, _zeros(ns), _zeros(n_int), _zeros(n_read), _zeros(ns), _zeros(ni),
        lake_of, W_front0=None if W_front is None else np.array(W_front, copy=True))
    project(net)
    return net


def _scale_masked(m, mask, budget):
    """Scale the masked entries so the heavier incident side has mass `budget`."""
    w = np.where(mask > 0, np.abs(m), 0.0)
    row = LIP * w.sum(1)
    col = LIP * w.sum(0)
    peak = float(max(row.max(initial=0.0), col.max(initial=0.0), 1e-12))
    return np.where(mask > 0, m * (budget / peak), 0.0)


def square_pool(x):
    """Open-loop arm-C front used by the bridge arms. x (..., 32, 22) -> (..., 22)."""
    car = x - x.mean(axis=-1, keepdims=True)
    v = G_FRONT * car
    t = np.tanh(v / 2.0)
    return (0.1 * t + t * t).mean(axis=-2)


def condition_sensory(net, features, v_rms=V_RMS, cap=SENSE_CAP):
    """Rescale each small-lake row of P on training features only. No labels."""
    features = np.asarray(features, np.float64)
    if net.P is None:
        raise ValueError("sensory conditioning is for the bridge arms")
    if features.ndim != 2 or features.shape[1] != NL:
        raise ValueError("features must be (rows, 22)")
    P = np.abs(net.P)
    achieved = []
    for i in range(net.ns):
        drive = features @ P[i]
        rms = float(np.sqrt(np.mean(drive ** 2)))
        if rms > 0:
            P[i] *= v_rms / rms
        mass = float(np.sum(np.abs(P[i])))
        if mass > cap:
            P[i] *= cap / mass
        drive = features @ P[i]
        achieved.append(float(np.sqrt(np.mean(drive ** 2))))
    net.P = P
    return {"v_rms_target": float(v_rms), "v_rms_median": float(np.median(achieved)),
            "v_rms_min": float(np.min(achieved)), "sense_cap": float(cap)}


def bridge_drive(net, features):
    return features @ net.P.T


def incoming_mass(net):
    """Lipschitz-weighted incoming mass of every free cell."""
    nb = net.n_read + net.n_int
    mass_s = LIP * (np.abs(net.W_si).sum(1) + np.abs(net.W_sr).sum(1) + np.abs(net.W_ss).sum(1) + net.A_small)
    mass_read = LIP * (np.abs(net.W_sr).sum(0) + np.abs(net.W_big[:net.n_read]).sum(1))
    mass_int = LIP * (np.abs(net.W_si).sum(0) + np.abs(net.W_big[net.n_read:]).sum(1) + np.abs(net.A_big).sum(0))
    mass_is = LIP * net.A_small
    mass_ib = LIP * np.abs(net.A_big).sum(1)
    return mass_s, mass_read, mass_int, mass_is, mass_ib, nb


def project(net, cap=FREE_CAP):
    """Symmetric projection onto free-free incoming mass <= cap."""
    fired = False
    for _ in range(40):
        mass_s, mass_read, mass_int, mass_is, mass_ib, _nb = incoming_mass(net)
        over = (np.any(mass_s > cap) or np.any(mass_read > cap) or np.any(mass_int > cap)
                or np.any(mass_is > cap) or np.any(mass_ib > cap))
        if not over:
            break
        fired = True
        f_s = np.minimum(1.0, cap / np.maximum(mass_s, 1e-12))
        f_r = np.minimum(1.0, cap / np.maximum(mass_read, 1e-12))
        f_i = np.minimum(1.0, cap / np.maximum(mass_int, 1e-12))
        f_is = np.minimum(1.0, cap / np.maximum(mass_is, 1e-12))
        f_ib = np.minimum(1.0, cap / np.maximum(mass_ib, 1e-12))
        net.W_si *= np.minimum(f_s[:, None], f_i[None, :])
        net.W_sr *= np.minimum(f_s[:, None], f_r[None, :])
        net.W_ss *= np.minimum(f_s[:, None], f_s[None, :])
        f_b = np.concatenate([f_r, f_i])
        net.W_big *= np.minimum(f_b[:, None], f_b[None, :])
        net.W_big = _sym(net.W_big)
        net.A_small *= np.minimum(f_s, f_is)
        net.A_big *= np.minimum(f_ib[:, None], f_i[None, :])
        net.W_ss *= net.ss_mask
    return fired


def _softmax_grad(s, y, temp):
    z = (s - s.max(axis=1, keepdims=True)) / temp
    e = np.exp(z)
    p = e / e.sum(axis=1, keepdims=True)
    oh = np.zeros_like(p)
    oh[np.arange(len(y)), y] = 1.0
    loss = float(-np.log(np.maximum(p[np.arange(len(y)), y], 1e-12)).mean())
    return (p - oh) / temp, loss


def _inhibit(net, s_s, s_int):
    v_is = (net.A_small * s_s + net.b_is) / ELL_I
    v_ib = (s_int @ net.A_big.T + net.b_ib) / ELL_I
    return rho(v_is), rho(v_ib), v_is, v_ib


def _leaks(net, s_is, s_ib):
    b = s_is.shape[0]
    if net.gamma == 0.0:
        return (np.ones((b, net.ns)), np.ones((b, net.n_int)), np.ones((b, net.n_read)))
    pool = s_ib.mean(axis=1, keepdims=True)
    ell_s = 1.0 + net.gamma * s_is
    ell_i = np.broadcast_to(1.0 + net.gamma * pool, (b, net.n_int)).copy()
    ell_r = np.broadcast_to(1.0 + net.gamma * pool, (b, net.n_read)).copy()
    return ell_s, ell_i, ell_r


def _rhs(net, s_s, s_i, s_r, s_is, s_ib, drive, nudge):
    s_b = np.concatenate([s_r, s_i], axis=1)
    big = s_b @ net.W_big.T
    rhs_r = big[:, :net.n_read] + s_s @ net.W_sr + net.b_r
    rhs_i = big[:, net.n_read:] + s_s @ net.W_si - s_ib @ net.A_big + net.b_i
    if nudge is not None:
        rhs_r = rhs_r - nudge
    rhs_s = (s_r @ net.W_sr.T + s_i @ net.W_si.T + s_s @ net.W_ss.T
             - net.A_small * s_is + net.b_s + drive)
    return rhs_s, rhs_i, rhs_r


def _pack(net, v_s, v_i, v_r, ell, y, temp, beta_signed, drive):
    s_s, s_i, s_r = rho(v_s), rho(v_i), rho(v_r)
    s_is, s_ib, v_is, v_ib = _inhibit(net, s_s, s_i)
    nudge = None
    if beta_signed != 0.0:
        nudge = beta_signed * _softmax_grad(s_r, y, temp)[0]
    rhs_s, rhs_i, rhs_r = _rhs(net, s_s, s_i, s_r, s_is, s_ib, drive, nudge)
    per = np.maximum(np.max(np.abs(ell[0] * v_s - rhs_s), 1),
                     np.maximum(np.max(np.abs(ell[1] * v_i - rhs_i), 1),
                                 np.max(np.abs(ell[2] * v_r - rhs_r), 1)))
    _, loss = _softmax_grad(s_r, y, temp)
    return {
        "v_s": v_s, "v_i": v_i, "v_r": v_r, "s_s": s_s, "s_i": s_i, "s_r": s_r, "s_o": s_r,
        "s_is": s_is, "s_ib": s_ib, "v_is": v_is, "v_ib": v_ib, "ell": ell,
        "per": per, "residual": float(np.max(per)) if len(per) else 0.0, "loss": loss,
        "ok": per < 0,
    }


def _inner(net, drive, y, beta_signed, ell, tol, budget, temp):
    b = drive.shape[0]
    v_s = np.zeros((b, net.ns))
    v_i = np.zeros((b, net.n_int))
    v_r = np.zeros((b, net.n_read))
    ell_s, ell_i, ell_r = ell
    dt = DT
    best = np.inf
    stall = 0
    for _ in range(budget):
        s_s, s_i, s_r = rho(v_s), rho(v_i), rho(v_r)
        s_is, s_ib, _, _ = _inhibit(net, s_s, s_i)
        nudge = None
        if beta_signed != 0.0:
            nudge = beta_signed * _softmax_grad(s_r, y, temp)[0]
        rhs_s, rhs_i, rhs_r = _rhs(net, s_s, s_i, s_r, s_is, s_ib, drive, nudge)
        r_s = -ell_s * v_s + rhs_s
        r_i = -ell_i * v_i + rhs_i
        r_r = -ell_r * v_r + rhs_r
        residual = float(max(np.max(np.abs(r_s)), np.max(np.abs(r_i)), np.max(np.abs(r_r))))
        if not np.isfinite(residual):
            break
        if residual < tol:
            break
        if residual < best * 0.999:
            best, stall = residual, 0
        else:
            stall += 1
            if stall >= 25:
                dt = max(dt * 0.5, 0.01)
                stall = 0
        v_s = v_s + dt * r_s
        v_i = v_i + dt * r_i
        v_r = v_r + dt * r_r
    st = _pack(net, v_s, v_i, v_r, ell, y, temp, beta_signed, drive)
    st["ok"] = st["per"] < tol
    return st


def settle(net, drive, y, beta_signed=0.0, *, ell_frozen=None, tol=TRAIN_TOL, budget=TRAIN_BUDGET, temp=TEMP):
    y = np.asarray(y, np.int64)
    b = drive.shape[0]
    if ell_frozen is not None:
        return _inner(net, drive, y, beta_signed, ell_frozen, tol, budget, temp)
    if net.gamma == 0.0:
        ones = (np.ones((b, net.ns)), np.ones((b, net.n_int)), np.ones((b, net.n_read)))
        return _inner(net, drive, y, beta_signed, ones, tol, budget, temp)
    ell = (np.ones((b, net.ns)), np.ones((b, net.n_int)), np.ones((b, net.n_read)))
    for _ in range(OUTER):
        state = _inner(net, drive, y, beta_signed, ell, tol, budget, temp)
        new = _leaks(net, state["s_is"], state["s_ib"])
        shift = max(float(np.max(np.abs(new[k] - ell[k]))) for k in range(3))
        ell = new
        if shift < 1e-4:
            break
    return _inner(net, drive, y, beta_signed, ell, tol, budget, temp)


def channel_drive(net, x):
    return drive_from_front(net, x)


def prepare_drive(net, batch):
    """batch is raw windows (B, 32, 22) or, for a bridge net, already (B, 22) features."""
    if net.kind == "channel":
        return channel_drive(net, batch)
    if batch.ndim == 3:
        batch = square_pool(batch)
    return bridge_drive(net, batch), None


def contrast_grads(net, plus, minus, x, g_u, beta=BETA):
    b = beta
    g = {
        "W_si": bilinear_descent_grad(plus["s_s"], plus["s_i"], minus["s_s"], minus["s_i"], b),
        "W_sr": bilinear_descent_grad(plus["s_s"], plus["s_r"], minus["s_s"], minus["s_r"], b),
        "W_ss": symmetric_quadratic_grad(plus["s_s"], minus["s_s"], b) * net.ss_mask,
        "W_big": symmetric_quadratic_grad(
            np.concatenate([plus["s_r"], plus["s_i"]], 1),
            np.concatenate([minus["s_r"], minus["s_i"]], 1), b),
        "A_small": ((plus["s_is"] * plus["s_s"]).mean(0) - (minus["s_is"] * minus["s_s"]).mean(0)) / (2.0 * b),
        "A_big": (np.einsum("bi,bj->ij", plus["s_ib"], plus["s_i"])
                  - np.einsum("bi,bj->ij", minus["s_ib"], minus["s_i"])) / (plus["s_i"].shape[0] * 2.0 * b),
        "b_s": (minus["s_s"] - plus["s_s"]).mean(0) / (2.0 * b),
        "b_i": (minus["s_i"] - plus["s_i"]).mean(0) / (2.0 * b),
        "b_r": (minus["s_r"] - plus["s_r"]).mean(0) / (2.0 * b),
        "b_is": (plus["s_is"] - minus["s_is"]).mean(0) / (2.0 * b),
        "b_ib": (plus["s_ib"] - minus["s_ib"]).mean(0) / (2.0 * b),
    }
    if net.learn_front and x is not None:
        d_dd = (minus["s_s"] - plus["s_s"]) / (2.0 * b)
        local = np.einsum("btc,btk->bck", g_u, x) / x.shape[1]
        g["W_front"] = np.einsum("bc,bck->ck", d_dd, local) / x.shape[0]
    return g


def _mask(net):
    net.W_ss *= net.ss_mask
    net.W_ss = _sym(net.W_ss)
    net.W_big = _sym(net.W_big)
    net.A_small = np.maximum(net.A_small, 0.0)
    net.A_big = np.maximum(net.A_big, 0.0)
    if not net.learn_sr:
        net.W_sr[:] = 0.0


def apply_grads(net, g, eta=ETA, eta_bias=ETA_BIAS):
    if net.learn_front and "W_front" in g:
        net.W_front = net.W_front - eta * g["W_front"]
    net.W_si = net.W_si - eta * g["W_si"]
    if net.learn_sr:
        net.W_sr = net.W_sr - eta * g["W_sr"]
    net.W_ss = net.W_ss - eta * g["W_ss"]
    net.W_big = net.W_big - eta * g["W_big"]
    net.A_small = net.A_small - eta * g["A_small"]
    net.A_big = net.A_big - eta * g["A_big"]
    net.b_s = net.b_s - eta_bias * g["b_s"]
    net.b_i = net.b_i - eta_bias * g["b_i"]
    net.b_r = net.b_r - eta_bias * g["b_r"]
    net.b_is = net.b_is - eta_bias * g["b_is"]
    net.b_ib = net.b_ib - eta_bias * g["b_ib"]
    _mask(net)


def readout_setpoint(net, state):
    """Variance setpoint on the four readout cells. No shared-mean bias, no critical gain."""
    act = state["s_r"]
    mean = act.mean(0)
    var = ((act - mean) ** 2).mean(0)
    if net.ema_mean is None:
        net.ema_mean, net.ema_var = mean, var
    else:
        net.ema_mean = EMA * net.ema_mean + (1.0 - EMA) * mean
        net.ema_var = EMA * net.ema_var + (1.0 - EMA) * var
    std = np.sqrt(np.maximum(net.ema_var, 0.0))
    alpha = np.clip(SIGMA_STAR / np.maximum(std, 1e-8), ALPHA_LO, ALPHA_HI)
    scale = np.sqrt(alpha)
    f = np.ones(net.n_read + net.n_int)
    f[:net.n_read] = scale
    net.W_big *= f[:, None] * f[None, :]
    net.W_big = _sym(net.W_big)
    if net.learn_sr:
        net.W_sr *= scale[None, :]
    return {"alpha": alpha, "std": std}


def phases_from_drive(net, drive, y, *, x=None, g_u=None, tol=TRAIN_TOL, budget=TRAIN_BUDGET, beta=BETA, temp=TEMP):
    free = settle(net, drive, y, 0.0, tol=tol, budget=budget, temp=temp)
    plus = settle(net, drive, y, beta, ell_frozen=free["ell"], tol=tol, budget=budget, temp=temp)
    minus = settle(net, drive, y, -beta, ell_frozen=free["ell"], tol=tol, budget=budget, temp=temp)
    return free, plus, minus, x, g_u


def _subset(state, mask):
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


def ep_step(net, batch, y, *, eta=ETA, eta_bias=ETA_BIAS, tol=TRAIN_TOL, budget=TRAIN_BUDGET, beta=BETA, temp=TEMP):
    if net.kind == "channel":
        drive, g_u = channel_drive(net, batch)
        x = batch
    else:
        if batch.ndim == 3:
            batch = square_pool(batch)
        drive, g_u, x = bridge_drive(net, batch), None, None
    free, plus, minus, x, g_u = phases_from_drive(
        net, drive, y, x=x, g_u=g_u, tol=tol, budget=budget, beta=beta, temp=temp)
    info = {"accepted": False, "free_residual": free["residual"], "kept": 0, "projected": False}
    mask = free["ok"] & plus["ok"] & minus["ok"]
    info["kept"] = int(mask.sum())
    if mask.mean() < 0.5:
        return info
    grads = contrast_grads(net, _subset(plus, mask), _subset(minus, mask),
                           None if x is None else x[mask], None if g_u is None else g_u[mask], beta=beta)
    apply_grads(net, grads, eta=eta, eta_bias=eta_bias)
    info["setpoint"] = readout_setpoint(net, _subset(free, mask))
    info["projected"] = bool(project(net))
    info["accepted"] = True
    info["loss"] = float(free["loss"])
    return info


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


def nudge_report(net, batch, y, beta=BETA, tol=TRAIN_TOL, budget=TRAIN_BUDGET):
    if net.kind == "channel":
        drive, g_u = channel_drive(net, batch)
    else:
        if batch.ndim == 3:
            batch = square_pool(batch)
        drive = bridge_drive(net, batch)
    free, plus, minus, _, _ = phases_from_drive(net, drive, y, tol=tol, budget=budget, beta=beta)
    mask = free["ok"] & plus["ok"] & minus["ok"]
    if mask.mean() < 0.5:
        return {"ok": False, "kept": int(mask.sum()), "residual": free["residual"]}
    if not np.all(mask):
        free, plus, minus = _subset(free, mask), _subset(plus, mask), _subset(minus, mask)
    d_s = _med_abs(plus["s_s"] - minus["s_s"])
    d_i = _med_abs(plus["s_i"] - minus["s_i"])
    d_r = _med_abs(plus["s_r"] - minus["s_r"])
    masses = incoming_mass(net)
    return {
        "ok": True, "kept": int(mask.sum()),
        "abs_delta": {"small_e": d_s, "integrator": d_i, "readout": d_r},
        "nudge_ratio": float(d_s / d_r) if d_r > 0 else 0.0,
        "free_mass_max": float(max(float(np.max(m)) for m in masses[:5])),
        "activity_std": {
            "small_e": layer_std_median(free["s_s"]),
            "integrator": layer_std_median(free["s_i"]),
            "readout": layer_std_median(free["s_r"]),
        },
    }


def promote(records):
    rows = list(records)
    if len(rows) != 3:
        raise ValueError("the screen gate is the three subjects")
    acc = float(np.mean([r["acc"] for r in rows]))
    settle_ok = all(float(r["settle_rate"]) == 1.0 and int(r["rejected_trials"]) == 0 for r in rows)
    return {"promote": bool(acc >= PROMOTE_ACC and settle_ok), "acc_mean": acc,
            "settle_ok": bool(settle_ok), "acc_bar": PROMOTE_ACC,
            "c_screen_mean": C_SCREEN_MEAN, "spatial_hier_mean": SPATIAL_HIER_MEAN}
