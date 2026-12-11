"""M26F: freeze the four outlet biases, and hold the outlet incoming mass.

Both arms use the M25F hierarchy. Equilibrium propagation does not keep an
outlet bias. Arm 2 rescales W_read, after the row zero-sum, so the largest
outlet incoming mass is 0.50 unless the 0.90 cap binds. The same matrix is
used in both directions.

Nothing here reads an E session.
"""
from __future__ import annotations

import numpy as np

from ep_eeg import m21f_core as G
from ep_eeg import m24f_core as H
from ep_eeg import m25f_core as M

ARM1 = "spatial_hier_dale_ei_zero_bias"
ARM2 = "spatial_hier_dale_ei_zero_bias_normed_wread"
ARMS = (ARM1, ARM2)
BAR = G.SPATIAL_HIER_MEAN + 0.025
FREE_CAP = 0.90
OUTLET_BUDGET = 0.50


def outlet_incoming_mass(h):
    """Lipschitz-weighted incoming mass of each outlet. Columns of W_read."""
    return G.LIP * np.abs(h.W_read).sum(axis=0)


def _freeze_bias(h):
    h.b_o[:] = 0.0


def project_arm1(h):
    """M25F row zero-sum and mass cap, then biases are exactly zero."""
    fired = bool(M.project_arm2(h))
    _freeze_bias(h)
    return fired


def hold_outlet_budget(h, target=OUTLET_BUDGET, cap=FREE_CAP):
    """One positive scale of W_read. Row sums stay zero. Only W_read is
    reduced if the free-free cap then binds."""
    h.W_read -= h.W_read.mean(axis=1, keepdims=True)
    _freeze_bias(h)
    mo = outlet_incoming_mass(h)
    peak = float(mo.max(initial=0.0))
    if peak > 1e-12:
        h.W_read *= target / peak
    h.W_read -= h.W_read.mean(axis=1, keepdims=True)
    _ms, mb, mo, _mis, _mib = H._masses(h)
    row = G.LIP * np.abs(h.W_read).sum(axis=1)
    other = mb - row
    factor = 1.0
    mo_max = float(mo.max(initial=0.0))
    if mo_max > cap:
        factor = min(factor, cap / mo_max)
    for i in range(row.shape[0]):
        if row[i] <= 1e-12:
            continue
        if float(other[i] + row[i]) > cap:
            room = max(0.0, cap - float(other[i]))
            factor = min(factor, room / float(row[i]))
    if factor < 1.0:
        h.W_read *= factor
    h.W_read -= h.W_read.mean(axis=1, keepdims=True)
    _freeze_bias(h)
    return factor


def project_arm2(h):
    fired = project_arm1(h)
    hold_outlet_budget(h)
    return fired


def build(rng, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    h = M.build_arm2(rng)
    h.m26_arm = arm
    if arm == ARM1:
        project_arm1(h)
    else:
        project_arm2(h)
    return h


def ep_step(h, features, y, **kwargs):
    info = H.ep_step_hier(h, features, y, **kwargs)
    if info.get("accepted"):
        if h.m26_arm == ARM1:
            info["projected"] = bool(project_arm1(h)) or bool(info.get("projected"))
        else:
            info["projected"] = bool(project_arm2(h)) or bool(info.get("projected"))
    _freeze_bias(h)
    return info


def constraint_residual(h):
    mo = outlet_incoming_mass(h)
    return {
        "wread_row_abs_max": float(np.max(np.abs(h.W_read.sum(axis=1)))),
        "bias_abs_max": float(np.max(np.abs(h.b_o))),
        "outlet_mass_max": float(mo.max(initial=0.0)),
        "outlet_mass": [float(v) for v in mo],
    }


def mass_max(h):
    return H.mass_max(h)


def promote_arm(arm, records):
    rows = list(records)
    if len(rows) != 3:
        raise ValueError("the screen gate is the three subjects")
    if arm not in ARMS:
        raise ValueError(arm)
    acc = float(np.mean([r["acc"] for r in rows]))
    settle_ok = all(float(r["settle_rate"]) == 1.0 and int(r["rejected_trials"]) == 0 for r in rows)
    mass_ok = all(float(r["free_mass_max"]) <= FREE_CAP + 1e-8 for r in rows)
    return {
        "promote": bool(acc >= BAR and settle_ok and mass_ok),
        "acc_mean": acc,
        "settle_ok": bool(settle_ok),
        "mass_ok": bool(mass_ok),
        "acc_bar": BAR,
        "c_screen_mean": G.C_SCREEN_MEAN,
        "spatial_hier_mean": G.SPATIAL_HIER_MEAN,
    }
