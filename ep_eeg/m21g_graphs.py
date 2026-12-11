"""M21G readouts on the M20G big_small graph.

Magnitudes stay inside the same 0.8 Lipschitz row-mass cap. New signs are
balanced and orthogonal. Reciprocal edges share one efficacy, so W stays
symmetric. Nothing here reads a session.
"""
from __future__ import annotations

import numpy as np
from cadence.learning import time_shared_entry

from . import m14 as M
from .m20g_graphs import (
    BIG_FROM_SMALL, BIG_LAT, BINS, RHO_CAP, SMALL_FROM_FRONT, SMALL_LAT,
    _Bag, _car, _finish,
)

ALPHA = float(np.exp(-0.5))
OUT_FROM_PORT = 0.50
PORT_BINS = 4
ARCHES = ("big_small_diff_init", "big_small_sparse_diff", "big_small_sparse_diff_carry")


def sylvester(n):
    H = np.array([[1.0]])
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H


def outlet_signs(n_small=22 * BINS, n_out=4):
    """Tiled Hadamard columns 1..4. Each column sums to 0 and the columns are orthogonal."""
    if n_small % 8 != 0 or n_out != 4:
        raise ValueError("the sign pattern needs 4 outlets and a multiple of 8 lakes")
    cols = sylvester(8)[:, 1:5]
    return np.tile(cols, (n_small // 8, 1))


def port_index(outlet):
    """Two channels, all four time bins. Channels of different outlets do not overlap."""
    channels = (int(outlet), int(outlet) + 11)
    ids, signs = [], []
    for ch, sgn in zip(channels, (1.0, -1.0)):
        for b in range(PORT_BINS):
            ids.append(ch * PORT_BINS + b)
            signs.append(sgn)
    return np.asarray(ids, int), np.asarray(signs, float)


def _populations(entry):
    ns = M.P * M.NL
    front0 = ns
    n_front = M.NL * M.P
    small0 = front0 + n_front
    n_small = M.NL * BINS
    big0 = small0 + n_small
    hidden = np.arange(big0, big0 + 4)
    out = np.arange(big0 + 4, big0 + 8)
    small = np.arange(small0, small0 + n_small).reshape(M.NL, BINS)
    n = big0 + 8
    return ns, front0, n_front, small, hidden, out, n, entry


def _front_and_lakes(bag, entry, small):
    width = M.P // BINS
    for c in range(M.NL):
        for b in range(BINS):
            times = np.arange(b * width, (b + 1) * width)
            bag.recip(entry[c, times], small[c, b:b + 1], np.ones(width), 1)
        bag.pairs(small[c], 2)


def _odd_even(n, front0, n_front, small, hidden):
    odd = np.ones(n)
    even = np.zeros(n)
    odd[front0:front0 + n_front] = M.SQ_ODD
    even[front0:front0 + n_front] = 1.0
    even[small.ravel()] = 1.0
    even[hidden] = 1.0
    return odd, even


def _decorate(g, small, hidden, arch, alpha):
    g["small"] = small
    g["hidden"] = np.asarray(hidden, int)
    g["carry_idx"] = np.asarray(hidden, int)
    g["alpha"] = float(alpha)
    g["arch"] = arch
    g["arm"] = arch
    return g


def build_diff_init(eta=0.3):
    """big_small topology. Small-lake to outlet signs are the Hadamard contrasts."""
    p0, q0, tie, entry = time_shared_entry(M.NL, M.P, M.NL)
    ns, front0, n_front, small, hidden, out, n, entry = _populations(entry)
    bag = _Bag.empty()
    bag.oneway(p0, q0, _car().ravel()[tie], tie)
    _front_and_lakes(bag, entry, small)
    weights = np.ones((small.size, 8))
    weights[:, 4:] = outlet_signs(small.size, 4)
    big = np.concatenate([hidden, out])
    bag.recip(small.ravel(), big, weights, 3)
    bag.pairs(big, 4)
    odd, even = _odd_even(n, front0, n_front, small, hidden)
    g = _finish(
        bag, n, ns, odd, even, out, entry.ravel(), entry, "big_small_diff_init", eta,
        {1: SMALL_FROM_FRONT, 2: SMALL_LAT, 3: BIG_FROM_SMALL, 4: BIG_LAT},
    )
    return _decorate(g, small, hidden, "big_small_diff_init", 0.0)


def build_sparse_diff(eta=0.3, arch="big_small_sparse_diff", alpha=0.0):
    """Each outlet's 0.50 budget sits on eight lakes, four plus and four minus."""
    p0, q0, tie, entry = time_shared_entry(M.NL, M.P, M.NL)
    ns, front0, n_front, small, hidden, out, n, entry = _populations(entry)
    bag = _Bag.empty()
    bag.oneway(p0, q0, _car().ravel()[tie], tie)
    _front_and_lakes(bag, entry, small)
    bag.recip(small.ravel(), hidden, np.ones((small.size, 4)), 3)
    for c in range(4):
        ids, signs = port_index(c)
        bag.recip(small.ravel()[ids], out[c:c + 1], signs, 7)
    big = np.concatenate([hidden, out])
    bag.pairs(big, 4)
    odd, even = _odd_even(n, front0, n_front, small, hidden)
    g = _finish(
        bag, n, ns, odd, even, out, entry.ravel(), entry, arch, eta,
        {1: SMALL_FROM_FRONT, 2: SMALL_LAT, 3: BIG_FROM_SMALL, 4: BIG_LAT, 7: OUT_FROM_PORT},
    )
    return _decorate(g, small, hidden, arch, alpha)


def build_sparse_diff_carry(eta=0.3):
    return build_sparse_diff(eta, arch="big_small_sparse_diff_carry", alpha=ALPHA)


def build(arch, eta=0.3):
    if arch == "big_small_diff_init":
        return build_diff_init(eta)
    if arch == "big_small_sparse_diff":
        return build_sparse_diff(eta)
    if arch == "big_small_sparse_diff_carry":
        return build_sparse_diff_carry(eta)
    raise KeyError(arch)


def outlet_matrix(g):
    """Signed weights from small lakes (rows) to the four outlets (columns)."""
    small = g["small"].ravel()
    out = np.asarray(g["out"], int)
    loc_s = {int(i): k for k, i in enumerate(small)}
    loc_o = {int(i): k for k, i in enumerate(out)}
    Mtx = np.zeros((len(small), len(out)))
    eff = np.asarray(g["lr"].brain.efficacy, float)
    pre = np.asarray(g["conn"].pre)
    post = np.asarray(g["conn"].post)
    for p, q, w in zip(pre, post, eff):
        if int(p) in loc_s and int(q) in loc_o:
            Mtx[loc_s[int(p)], loc_o[int(q)]] = w
    return Mtx


def weight_mode_split(Mtx):
    """Fraction of ||M||_F^2 in the constant small-lake direction, and the rest."""
    ones = np.ones(Mtx.shape[0])
    common = float(np.sum((Mtx.T @ ones) ** 2) / len(ones))
    total = float(np.sum(Mtx ** 2))
    frac = 0.0 if total == 0.0 else common / total
    return {"common_energy": common, "total_energy": total, "common_fraction": frac,
            "diff_fraction": 1.0 - frac}


def activity_mode_split(act):
    """act is (trials, 4). Differential rms over the absolute common mode."""
    act = np.asarray(act, float)
    common = act.mean(axis=1)
    diff = np.sqrt(np.mean((act - common[:, None]) ** 2, axis=1))
    denom = np.mean(np.abs(common))
    ratio = float(np.mean(diff) / denom) if denom > 0.0 else float("inf")
    return {"common_abs_mean": float(np.mean(np.abs(common))),
            "diff_rms_mean": float(np.mean(diff)),
            "diff_over_common": ratio}
