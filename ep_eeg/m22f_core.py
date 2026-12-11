"""M22F: move the Dale readout off s≈0 with a bias, not a synaptic scale.

Both arms keep the M21F Dale mask (inhibition reads only the 12 integrators)
and the 0.90 free-free mass cap. Neither multiplies readout synapses, and
neither uses a gamma=4 shunt.

Nothing here reads an E session.
"""
from __future__ import annotations

import numpy as np

from ep_eeg import m21f_core as G

TARGET = 0.20
ETA_SHARED = 0.02
ETA_INTRINSIC = 0.01
EMA_INTRINSIC = 0.99

# Published comparators. Same unrounded figures as the M21F preregistration.
C_SCREEN_MEAN = G.C_SCREEN_MEAN
SPATIAL_HIER_MEAN = G.SPATIAL_HIER_MEAN
PROMOTE_ACC = 0.485

ARMS = ("dale_shared_bias_op", "dale_intrinsic_homeostasis")


def build(rng, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    net = G.build(rng, "dale_readout_setpoint")
    if net.gamma != 0.0:
        raise RuntimeError("M22F does not shunt")
    net.m22_arm = arm
    net.b_shared = 0.0
    net.ema_r = None
    return net


def shared_bias(net, s_r):
    """One increment, added to every readout bias, from the training free-phase mean."""
    mu = float(np.mean(s_r))
    delta = ETA_SHARED * (TARGET - mu)
    net.b_r = net.b_r + delta
    net.b_shared = float(net.b_shared) + delta
    return {"mean": mu, "delta": float(delta), "b_shared": float(net.b_shared)}


def intrinsic_bias(net, s_r):
    """Per-readout bias toward the same target, through a slow EMA of the batch mean.

    The EMA averages across batches, so a class that dominates one batch does not
    set the bias. Cells whose long-run rate sits above the target are pulled down.
    """
    batch_mean = np.mean(s_r, axis=0)
    if net.ema_r is None:
        net.ema_r = np.array(batch_mean, dtype=np.float64, copy=True)
    else:
        net.ema_r = EMA_INTRINSIC * net.ema_r + (1.0 - EMA_INTRINSIC) * batch_mean
    delta = ETA_INTRINSIC * (TARGET - net.ema_r)
    net.b_r = net.b_r + delta
    return {"batch_mean": batch_mean, "ema": np.array(net.ema_r, copy=True), "delta": delta}


def ep_step(net, batch, y, **kwargs):
    """M21F step with the multiplicative readout setpoint removed."""
    if net.kind != "channel":
        raise RuntimeError("M22F stays on the Dale channel graph")
    drive, g_u = G.channel_drive(net, batch)
    free, plus, minus, x, g_u = G.phases_from_drive(
        net, drive, y, x=batch, g_u=g_u,
        tol=kwargs.get("tol", G.TRAIN_TOL), budget=kwargs.get("budget", G.TRAIN_BUDGET),
        beta=kwargs.get("beta", G.BETA), temp=kwargs.get("temp", G.TEMP))
    info = {"accepted": False, "free_residual": free["residual"], "kept": 0, "projected": False}
    mask = free["ok"] & plus["ok"] & minus["ok"]
    info["kept"] = int(mask.sum())
    if float(mask.mean()) < 0.5:
        return info
    grads = G.contrast_grads(
        net, G._subset(plus, mask), G._subset(minus, mask), batch[mask], g_u[mask],
        beta=kwargs.get("beta", G.BETA))
    G.apply_grads(net, grads, eta=kwargs.get("eta", G.ETA), eta_bias=kwargs.get("eta_bias", G.ETA_BIAS))
    s_r = free["s_r"][mask]
    if net.m22_arm == "dale_shared_bias_op":
        info["bias"] = shared_bias(net, s_r)
    else:
        info["bias"] = intrinsic_bias(net, s_r)
    info["projected"] = bool(G.project(net))
    info["accepted"] = True
    info["loss"] = float(free["loss"])
    return info


def promote(records):
    rows = list(records)
    if len(rows) != 3:
        raise ValueError("the screen gate is the three subjects")
    acc = float(np.mean([r["acc"] for r in rows]))
    settle_ok = all(float(r["settle_rate"]) == 1.0 and int(r["rejected_trials"]) == 0 for r in rows)
    return {"promote": bool(acc >= PROMOTE_ACC and settle_ok), "acc_mean": acc,
            "settle_ok": bool(settle_ok), "acc_bar": PROMOTE_ACC,
            "c_screen_mean": C_SCREEN_MEAN, "spatial_hier_mean": SPATIAL_HIER_MEAN}
