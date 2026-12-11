"""Spectral Green's function of an EP graph.

Equilibrium of the cadence even-odd net, with linear sources clamped:

    v = W s(v) + bias + drive
    W[pre, post] = efficacy,  input at post = sum_pre W[pre, post] s[pre]

Differentiating at a fixed point gives

    (I - J) dv = d(drive),    J[post, pre] = W[pre, post] * slope(pre)

on the free neurons. Sources do not move. The absolute comparison matrix |J|
has resolvent (I - |J|)^{-1}, which is the gain when every hop adds in phase.
"""
from __future__ import annotations

import numpy as np


def free_ids(g):
    return np.arange(int(g["ns"]), int(g["n"]), dtype=int)


def jacobian(g, slope):
    """Signed free-block Jacobian. ``slope`` is length n, one value per neuron."""
    slope = np.asarray(slope, float).reshape(-1)
    if slope.shape != (g["n"],):
        raise ValueError("slope must have one entry per neuron")
    conn = g["conn"]
    eff = np.asarray(g["lr"].brain.efficacy, float)
    ids = free_ids(g)
    pos = np.full(g["n"], -1, dtype=int)
    pos[ids] = np.arange(len(ids))
    pre = np.asarray(conn.pre)
    post = np.asarray(conn.post)
    keep = (pos[pre] >= 0) & (pos[post] >= 0)
    n_free = len(ids)
    J = np.zeros((n_free, n_free))
    np.add.at(J, (pos[post[keep]], pos[pre[keep]]), eff[keep] * slope[pre[keep]])
    return J, ids


def local_index(ids, neurons):
    pos = {int(i): k for k, i in enumerate(np.asarray(ids))}
    out = [pos[int(i)] for i in np.asarray(neurons, int).ravel()]
    return np.asarray(out, int)


def resolvent_metrics(J, filter_local, outlet_local):
    """Absolute-resolvent credit of a unit outlet nudge, plus the signed spectrum.

    delta: mean over filters and outlets of (I-|J|)^{-1}[filter, outlet]
    epsilon: delta * n_filters. Equal-share of one unit of credit mass is epsilon = 1.
    phi: fraction of the absolute column mass that lands on filters.
    """
    J = np.asarray(J, float)
    A = np.abs(J)
    n = A.shape[0]
    eye = np.eye(n)
    rho_inf = float(A.sum(axis=1).max()) if n else 0.0
    rho_one = float(A.sum(axis=0).max()) if n else 0.0
    ev = np.linalg.eigvals(J) if n else np.array([0j])
    gap = float(1.0 - np.max(ev.real))
    spectral_radius = float(np.max(np.abs(ev)))
    max_imag = float(np.max(np.abs(ev.imag)))
    if rho_inf >= 1.0:
        raise ValueError(f"absolute row mass {rho_inf} is not a contraction")
    G = np.linalg.inv(eye - A)
    f = np.asarray(filter_local, int)
    o = np.asarray(outlet_local, int)
    block = G[np.ix_(f, o)]
    columns = G[:, o]
    delta = float(block.mean())
    epsilon = float(delta * len(f))
    col_mass = columns.sum(axis=0)
    phi = float(np.mean(block.sum(axis=0) / col_mass))
    two_hop = (A @ A)[np.ix_(f, o)]
    return {
        "n_free": int(n),
        "n_filters": int(len(f)),
        "n_outlets": int(len(o)),
        "delta": delta,
        "epsilon": epsilon,
        "phi": phi,
        "rho_inf": rho_inf,
        "rho_one": rho_one,
        "gap": gap,
        "spectral_radius": spectral_radius,
        "max_imag": max_imag,
        "two_hop": float(two_hop.mean()),
        "column_mass_mean": float(col_mass.mean()),
        "mass_bound": float(1.0 / (1.0 - rho_one)),
    }


def cosine(a, b):
    a = np.asarray(a, float).ravel()
    b = np.asarray(b, float).ravel()
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0.0 or nb == 0.0:
        return float("nan")
    return float(a @ b / (na * nb))
