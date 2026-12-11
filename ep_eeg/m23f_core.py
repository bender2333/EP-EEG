"""M23F: homeostasis alone writes the four readout biases.

Equilibrium propagation still updates every synapse. It does not update the
readout biases. The Dale mask and the 0.90 free-free mass cap are unchanged.
There is no shunt and no multiplicative readout scaling.

Nothing here reads an E session.
"""
from __future__ import annotations

import numpy as np

from ep_eeg import m21f_core as G
from ep_eeg.m22f_core import (
    C_SCREEN_MEAN,
    EMA_INTRINSIC,
    ETA_INTRINSIC,
    ETA_SHARED,
    SPATIAL_HIER_MEAN,
    TARGET,
    intrinsic_bias,
    shared_bias,
)

PROMOTE_ACC = 0.485
ARMS = ("dale_homeo_only_shared", "dale_homeo_only_intrinsic")


def build(rng, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    net = G.build(rng, "dale_readout_setpoint")
    if net.gamma != 0.0 or net.A_big.shape[1] != G.N_INT:
        raise RuntimeError("M23F keeps the Dale mask and no shunt")
    net.m23_arm = arm
    net.b_shared = 0.0
    net.ema_r = None
    net.b_r[:] = 0.0
    return net


def synaptic_readout_current(net, state):
    """Mean synaptic current into the readouts, excluding b_r. ell = 1 on these arms."""
    s_b = np.concatenate([state["s_r"], state["s_i"]], axis=1)
    big = s_b @ net.W_big.T
    synaptic = big[:, :net.n_read] + state["s_s"] @ net.W_sr
    return {
        "synaptic_mean": float(np.mean(synaptic)),
        "bias_mean": float(np.mean(net.b_r)),
        "activity_mean": float(np.mean(state["s_r"])),
        "synaptic_per_cell": np.mean(synaptic, axis=0),
    }


def ep_step(net, batch, y, **kwargs):
    if net.kind != "channel":
        raise RuntimeError("M23F stays on the Dale channel graph")
    beta = kwargs.get("beta", G.BETA)
    drive, g_u = G.channel_drive(net, batch)
    free, plus, minus, _, _ = G.phases_from_drive(
        net, drive, y, x=batch, g_u=g_u,
        tol=kwargs.get("tol", G.TRAIN_TOL), budget=kwargs.get("budget", G.TRAIN_BUDGET),
        beta=beta, temp=kwargs.get("temp", G.TEMP))
    info = {"accepted": False, "free_residual": free["residual"], "kept": 0, "projected": False}
    mask = free["ok"] & plus["ok"] & minus["ok"]
    info["kept"] = int(mask.sum())
    if float(mask.mean()) < 0.5:
        return info
    saved = np.array(net.b_r, copy=True)
    grads = G.contrast_grads(
        net, G._subset(plus, mask), G._subset(minus, mask), batch[mask], g_u[mask], beta=beta)
    G.apply_grads(net, grads, eta=kwargs.get("eta", G.ETA), eta_bias=kwargs.get("eta_bias", G.ETA_BIAS))
    net.b_r = saved
    s_r = free["s_r"][mask]
    if net.m23_arm == "dale_homeo_only_shared":
        info["bias"] = shared_bias(net, s_r)
    else:
        info["bias"] = intrinsic_bias(net, s_r)
    info["projected"] = bool(G.project(net))
    info["accepted"] = True
    info["loss"] = float(free["loss"])
    info["bias_mean"] = float(np.mean(net.b_r))
    return info


def promote(records):
    rows = list(records)
    if len(rows) != 3:
        raise ValueError("the screen gate is the three subjects")
    acc = float(np.mean([r["acc"] for r in rows]))
    settle_ok = all(float(r["settle_rate"]) == 1.0 and int(r["rejected_trials"]) == 0 for r in rows)
    mass_ok = all(float(r["free_mass_max"]) <= G.FREE_CAP + 1e-8 for r in rows)
    return {"promote": bool(acc >= PROMOTE_ACC and settle_ok and mass_ok), "acc_mean": acc,
            "settle_ok": bool(settle_ok), "mass_ok": bool(mass_ok), "acc_bar": PROMOTE_ACC,
            "c_screen_mean": C_SCREEN_MEAN, "spatial_hier_mean": SPATIAL_HIER_MEAN}
