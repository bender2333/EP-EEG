"""M24F: isolate the Dale readout from big-lake recurrence, and add Dale
inhibition inside the Big Lake / Small Lakes graph.

Nothing here reads an E session.
"""
from __future__ import annotations

import numpy as np

from ep_eeg import m21f_core as G
from ep_eeg.m22f_core import ETA_INTRINSIC, TARGET, intrinsic_bias
from ep_eeg.m20f_core import bilinear_descent_grad, symmetric_quadratic_grad, _sym

ARM1 = "dale_no_big_recurrent_to_out"
ARM2 = "spatial_hier_dale_ei"
ARMS = (ARM1, ARM2)
ARM1_BAR = 0.485
ARM2_BAR = G.SPATIAL_HIER_MEAN + 0.025
FREE_CAP = 0.90
LIP = 0.5
ETA = 0.05
ETA_BIAS = 0.005


def isolate_readout(net):
    """W_big into and out of the readout cells is fixed at 0."""
    n = net.n_read
    net.W_big[:n, :] = 0.0
    net.W_big[:, :n] = 0.0
    return net


def build_arm1(rng):
    from ep_eeg.m23f_core import build as build23
    net = build23(rng, "dale_homeo_only_intrinsic")
    net.m24_arm = ARM1
    isolate_readout(net)
    return net


def ep_step_arm1(net, batch, y, **kwargs):
    from ep_eeg.m23f_core import ep_step as step23
    # Run the M23 intrinsic step, then strip any recurrence the gradient wrote.
    saved_arm = net.m23_arm
    net.m23_arm = "dale_homeo_only_intrinsic"
    info = step23(net, batch, y, **kwargs)
    net.m23_arm = saved_arm
    isolate_readout(net)
    return info


def synaptic_arm1(net, state):
    """Readout current after isolation: small-lake cross only, plus bias."""
    synaptic = state["s_s"] @ net.W_sr
    return {
        "synaptic_mean": float(np.mean(synaptic)),
        "bias_mean": float(np.mean(net.b_r)),
        "activity_mean": float(np.mean(state["s_r"])),
        "synaptic_per_cell": [float(v) for v in np.mean(synaptic, 0)],
    }


# ---------------------------------------------------------------- arm 2
def rho_odd(v):
    return np.tanh(np.asarray(v, np.float64) / 2.0)


def rho_odd_prime(v):
    a = np.tanh(np.asarray(v, np.float64) / 2.0)
    return 0.5 * (1.0 - a * a)


class Hier:
    """M20D spatial_hier widths, plus one I-cell per small lake and two in the big lake."""

    def __init__(self):
        self.kind = "hier"
        self.ns = 12
        self.nb = 12
        self.no = 4
        self.n_is = 3
        self.n_ib = 2
        self.per = 4


def _scale(m, budget):
    m = np.asarray(m, np.float64)
    row = LIP * np.abs(m).sum(1)
    col = LIP * np.abs(m).sum(0)
    peak = float(max(row.max(initial=0.0), col.max(initial=0.0), 1e-12))
    return m * (budget / peak)


def build_hier(rng):
    rng = np.random.default_rng(rng) if not isinstance(rng, np.random.Generator) else rng
    h = Hier()
    P = np.zeros((h.ns, G.NL))
    for li, (_name, chs) in enumerate(G.LAKES):
        P[li * 4:(li + 1) * 4, list(chs)] = rng.uniform(0.5, 1.5, size=(4, len(chs)))
    bridge = np.zeros((h.ns, h.nb))
    for i in range(h.ns):
        for j in range(h.nb):
            bridge[i, j] = 1.0 if i == j else G.BRIDGE_OFF * (1.0 if rng.random() < 0.5 else -1.0)
    bridge = _scale(bridge, 0.40)
    mask = np.zeros((h.ns, h.ns))
    for li in range(3):
        sl = slice(li * 4, (li + 1) * 4)
        mask[sl, sl] = 1.0
    np.fill_diagonal(mask, 0.0)
    W_ss = np.zeros((h.ns, h.ns))
    for a, b in zip(*np.where(np.triu(mask, 1) > 0)):
        sign = 1.0 if rng.random() < 0.5 else -1.0
        W_ss[a, b] = W_ss[b, a] = sign
    W_ss = np.where(mask > 0, W_ss, 0.0)
    peak = float(max((LIP * np.abs(W_ss).sum(1)).max(), 1e-12))
    W_ss *= 0.30 / peak
    W_bb = _scale(_sym(rng.normal(size=(h.nb, h.nb))), 0.12)
    W_read = _scale(np.where(rng.random((h.nb, h.no)) < 0.5, 1.0, -1.0), 0.63)
    A_s = np.zeros((h.n_is, h.ns))
    for li in range(3):
        A_s[li, li * 4:(li + 1) * 4] = 0.20 / LIP
    A_b = _scale(np.abs(rng.normal(size=(h.n_ib, h.nb))), 0.15)
    h.P = P
    h.bridge = bridge
    h.W_ss = W_ss
    h.ss_mask = mask
    h.W_bb = W_bb
    h.W_read = W_read
    h.A_s = A_s
    h.A_b = A_b
    h.b_s = np.zeros(h.ns)
    h.b_b = np.zeros(h.nb)
    h.b_o = np.zeros(h.no)
    h.b_is = np.zeros(h.n_is)
    h.b_ib = np.zeros(h.n_ib)
    project_hier(h)
    h.m24_arm = ARM2
    return h


def condition_hier(h, features):
    features = np.asarray(features, np.float64)
    P = np.abs(h.P)
    achieved = []
    for i in range(h.ns):
        drive = features @ P[i]
        rms = float(np.sqrt(np.mean(drive ** 2)))
        if rms > 0:
            P[i] *= 1.0 / rms
        mass = float(np.sum(np.abs(P[i])))
        if mass > 8.0:
            P[i] *= 8.0 / mass
        achieved.append(float(np.sqrt(np.mean((features @ P[i]) ** 2))))
    h.P = P
    return {"v_rms_median": float(np.median(achieved)), "v_rms_min": float(np.min(achieved))}


def _masses(h):
    ms = LIP * (np.abs(h.W_ss).sum(1) + np.abs(h.bridge).sum(1) + np.abs(h.A_s).sum(0))
    mb = LIP * (np.abs(h.bridge).sum(0) + np.abs(h.W_bb).sum(1) + np.abs(h.W_read).sum(1) + np.abs(h.A_b).sum(0))
    mo = LIP * np.abs(h.W_read).sum(0)
    mis = LIP * np.abs(h.A_s).sum(1)
    mib = LIP * np.abs(h.A_b).sum(1)
    return ms, mb, mo, mis, mib


def project_hier(h, cap=FREE_CAP):
    fired = False
    for _ in range(40):
        ms, mb, mo, mis, mib = _masses(h)
        if not (np.any(ms > cap) or np.any(mb > cap) or np.any(mo > cap) or np.any(mis > cap) or np.any(mib > cap)):
            break
        fired = True
        fs = np.minimum(1.0, cap / np.maximum(ms, 1e-12))
        fb = np.minimum(1.0, cap / np.maximum(mb, 1e-12))
        fo = np.minimum(1.0, cap / np.maximum(mo, 1e-12))
        fis = np.minimum(1.0, cap / np.maximum(mis, 1e-12))
        fib = np.minimum(1.0, cap / np.maximum(mib, 1e-12))
        h.bridge *= np.minimum(fs[:, None], fb[None, :])
        h.W_ss *= np.minimum(fs[:, None], fs[None, :])
        h.W_bb *= np.minimum(fb[:, None], fb[None, :])
        h.W_read *= np.minimum(fb[:, None], fo[None, :])
        h.A_s *= np.minimum(fis[:, None], fs[None, :])
        h.A_b *= np.minimum(fib[:, None], fb[None, :])
        h.W_ss *= h.ss_mask
        h.W_ss = _sym(h.W_ss)
        h.W_bb = _sym(h.W_bb)
        h.A_s = np.maximum(h.A_s, 0.0)
        h.A_b = np.maximum(h.A_b, 0.0)
        for li in range(3):
            sl = slice(li * 4, (li + 1) * 4)
            keep = np.zeros_like(h.A_s)
            keep[li, sl] = 1.0
            # zero outside the lake without touching this lake's row
        h.A_s = _lake_keep(h.A_s)
    return fired


def _lake_keep(A):
    out = np.zeros_like(A)
    for li in range(3):
        sl = slice(li * 4, (li + 1) * 4)
        out[li, sl] = A[li, sl]
    return out


def _softmax(s, y, temp):
    z = (s - s.max(1, keepdims=True)) / temp
    e = np.exp(z)
    p = e / e.sum(1, keepdims=True)
    oh = np.zeros_like(p)
    oh[np.arange(len(y)), y] = 1.0
    loss = float(-np.log(np.maximum(p[np.arange(len(y)), y], 1e-12)).mean())
    return (p - oh) / temp, loss


def _rhs(h, s_s, s_b, s_o, drive, nudge):
    v_is = h.A_s @ s_s.T + h.b_is[:, None]
    v_ib = h.A_b @ s_b.T + h.b_ib[:, None]
    s_is = rho_odd(v_is).T
    s_ib = rho_odd(v_ib).T
    rhs_s = s_s @ h.W_ss.T + s_b @ h.bridge.T - s_is @ h.A_s + h.b_s + drive
    rhs_b = s_s @ h.bridge + s_b @ h.W_bb.T + s_o @ h.W_read.T - s_ib @ h.A_b + h.b_b
    rhs_o = s_b @ h.W_read + h.b_o
    if nudge is not None:
        rhs_o = rhs_o - nudge
    return rhs_s, rhs_b, rhs_o, s_is, s_ib, v_is.T, v_ib.T


def _inner_h(h, drive, y, beta, tol, budget, temp):
    b = drive.shape[0]
    v_s = np.zeros((b, h.ns))
    v_b = np.zeros((b, h.nb))
    v_o = np.zeros((b, h.no))
    dt, best, stall = 0.25, np.inf, 0
    y = np.asarray(y, np.int64)
    for _ in range(budget):
        s_s, s_b, s_o = rho_odd(v_s), rho_odd(v_b), rho_odd(v_o)
        nudge = None
        if beta != 0.0:
            nudge = beta * _softmax(s_o, y, temp)[0]
        rhs_s, rhs_b, rhs_o, s_is, s_ib, v_is, v_ib = _rhs(h, s_s, s_b, s_o, drive, nudge)
        r_s, r_b, r_o = -v_s + rhs_s, -v_b + rhs_b, -v_o + rhs_o
        residual = float(max(np.max(np.abs(r_s)), np.max(np.abs(r_b)), np.max(np.abs(r_o))))
        if not np.isfinite(residual) or residual < tol:
            break
        if residual < best * 0.999:
            best, stall = residual, 0
        else:
            stall += 1
            if stall >= 25:
                dt = max(dt * 0.5, 0.01)
                stall = 0
        v_s += dt * r_s
        v_b += dt * r_b
        v_o += dt * r_o
    s_s, s_b, s_o = rho_odd(v_s), rho_odd(v_b), rho_odd(v_o)
    nudge = None if beta == 0.0 else beta * _softmax(s_o, y, temp)[0]
    rhs_s, rhs_b, rhs_o, s_is, s_ib, v_is, v_ib = _rhs(h, s_s, s_b, s_o, drive, nudge)
    per = np.maximum(np.max(np.abs(v_s - rhs_s), 1), np.maximum(np.max(np.abs(v_b - rhs_b), 1), np.max(np.abs(v_o - rhs_o), 1)))
    _, loss = _softmax(s_o, y, temp)
    return {"v_s": v_s, "v_b": v_b, "v_o": v_o, "s_s": s_s, "s_b": s_b, "s_o": s_o, "s_r": s_o,
            "s_is": s_is, "s_ib": s_ib, "ok": per < tol, "residual": float(np.max(per)), "loss": loss, "per": per}


def settle_h(h, drive, y, beta=0.0, tol=G.TRAIN_TOL, budget=G.TRAIN_BUDGET, temp=G.TEMP):
    return _inner_h(h, drive, y, beta, tol, budget, temp)


def _mask_h(h):
    h.W_ss = _sym(h.W_ss * h.ss_mask)
    h.W_bb = _sym(h.W_bb)
    h.A_s = np.maximum(_lake_keep(h.A_s), 0.0)
    h.A_b = np.maximum(h.A_b, 0.0)


def _lake_keep(A):
    out = np.zeros_like(A)
    for li in range(A.shape[0]):
        sl = slice(li * 4, (li + 1) * 4)
        if sl.stop <= A.shape[1]:
            out[li, sl] = A[li, sl]
    return out


def ep_step_hier(h, features, y, eta=ETA, eta_bias=ETA_BIAS, tol=G.TRAIN_TOL, budget=G.TRAIN_BUDGET, beta=G.BETA, temp=G.TEMP):
    drive = features @ h.P.T
    free = settle_h(h, drive, y, 0.0, tol, budget, temp)
    plus = settle_h(h, drive, y, beta, tol, budget, temp)
    minus = settle_h(h, drive, y, -beta, tol, budget, temp)
    info = {"accepted": False, "kept": 0, "free_residual": free["residual"], "projected": False}
    mask = free["ok"] & plus["ok"] & minus["ok"]
    info["kept"] = int(mask.sum())
    if float(mask.mean()) < 0.5:
        return info
    sp, sm = {k: plus[k][mask] for k in ("s_s", "s_b", "s_o", "s_is", "s_ib")}, {k: minus[k][mask] for k in ("s_s", "s_b", "s_o", "s_is", "s_ib")}
    B = sp["s_s"].shape[0]
    h.bridge = h.bridge - eta * bilinear_descent_grad(sp["s_s"], sp["s_b"], sm["s_s"], sm["s_b"], beta)
    h.W_ss = h.W_ss - eta * (symmetric_quadratic_grad(sp["s_s"], sm["s_s"], beta) * h.ss_mask)
    h.W_bb = h.W_bb - eta * symmetric_quadratic_grad(sp["s_b"], sm["s_b"], beta)
    h.W_read = h.W_read - eta * bilinear_descent_grad(sp["s_b"], sp["s_o"], sm["s_b"], sm["s_o"], beta)
    h.A_s = h.A_s - eta * ((np.einsum("bi,bj->ij", sp["s_is"], sp["s_s"]) - np.einsum("bi,bj->ij", sm["s_is"], sm["s_s"])) / (B * 2.0 * beta))
    h.A_b = h.A_b - eta * ((np.einsum("bi,bj->ij", sp["s_ib"], sp["s_b"]) - np.einsum("bi,bj->ij", sm["s_ib"], sm["s_b"])) / (B * 2.0 * beta))
    h.b_s = h.b_s - eta_bias * (sm["s_s"] - sp["s_s"]).mean(0) / (2.0 * beta)
    h.b_b = h.b_b - eta_bias * (sm["s_b"] - sp["s_b"]).mean(0) / (2.0 * beta)
    h.b_o = h.b_o - eta_bias * (sm["s_o"] - sp["s_o"]).mean(0) / (2.0 * beta)
    h.b_is = h.b_is - eta_bias * (sp["s_is"] - sm["s_is"]).mean(0) / (2.0 * beta)
    h.b_ib = h.b_ib - eta_bias * (sp["s_ib"] - sm["s_ib"]).mean(0) / (2.0 * beta)
    _mask_h(h)
    info["projected"] = bool(project_hier(h))
    info["accepted"] = True
    info["loss"] = float(free["loss"])
    return info


def synaptic_hier(h, state):
    synaptic = state["s_b"] @ h.W_read
    return {
        "synaptic_mean": float(np.mean(synaptic)),
        "bias_mean": float(np.mean(h.b_o)),
        "activity_mean": float(np.mean(state["s_o"])),
        "synaptic_per_cell": [float(v) for v in np.mean(synaptic, 0)],
    }


def mass_max(obj):
    if isinstance(obj, Hier):
        return float(max(float(np.max(m)) for m in _masses(obj)))
    return float(max(float(np.max(m)) for m in G.incoming_mass(obj)[:5]))


def promote_arm(arm, records):
    rows = list(records)
    if len(rows) != 3:
        raise ValueError("the screen gate is the three subjects")
    acc = float(np.mean([r["acc"] for r in rows]))
    settle_ok = all(float(r["settle_rate"]) == 1.0 and int(r["rejected_trials"]) == 0 for r in rows)
    mass_ok = all(float(r["free_mass_max"]) <= FREE_CAP + 1e-8 for r in rows)
    bar = ARM1_BAR if arm == ARM1 else ARM2_BAR
    return {"promote": bool(acc >= bar and settle_ok and mass_ok), "acc_mean": acc,
            "settle_ok": bool(settle_ok), "mass_ok": bool(mass_ok), "acc_bar": bar,
            "c_screen_mean": G.C_SCREEN_MEAN, "spatial_hier_mean": G.SPATIAL_HIER_MEAN}
