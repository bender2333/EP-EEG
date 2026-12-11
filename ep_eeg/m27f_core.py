"""M27F: reserve readout mass inside the 0.90 cap, and drop big-lake Dale.

Arm 1 caps big-lake recurrence other than W_read at 0.40 and then sets the
outlet incoming mass to 0.50. Outlet biases stay at 0 and W_read rows stay
zero-sum. Arm 2 keeps Dale inhibition only in the small lakes. Outlet biases
are updated by equilibrium propagation.

Nothing here reads an E session.
"""
from __future__ import annotations

import numpy as np

from ep_eeg import m21f_core as G
from ep_eeg import m24f_core as H
from ep_eeg import m25f_core as P
from ep_eeg.m20f_core import _sym
from ep_eeg.m24f_core import _mask_h
from ep_eeg.m26f_core import hold_outlet_budget

ARM1 = "spatial_hier_dale_ei_split_budget"
ARM2 = "spatial_hier_small_lake_ei_only"
ARMS = (ARM1, ARM2)
BAR = G.SPATIAL_HIER_MEAN + 0.025
FREE_CAP = 0.90
REC_CAP = 0.40
OUTLET_BUDGET = 0.50

# Published nine-subject vectors, reports/M20D.md. Subjects 1..9.
C_SEED = {
    0: (0.4479166666666667, 0.25, 0.3229166666666667, 0.25, 0.25, 0.2604166666666667, 0.25, 0.59375, 0.4375),
    1: (0.25, 0.25, 0.2916666666666667, 0.25, 0.25, 0.2916666666666667, 0.25, 0.3645833333333333, 0.4270833333333333),
    2: (0.4479166666666667, 0.25, 0.3854166666666667, 0.25, 0.25, 0.2916666666666667, 0.34375, 0.5104166666666666, 0.4166666666666667),
}
HIER_SEED = {
    0: (0.4583333333333333, 0.2395833333333333, 0.46875, 0.25, 0.2395833333333333, 0.25, 0.4270833333333333, 0.5833333333333334, 0.4895833333333333),
    1: (0.4791666666666667, 0.2916666666666667, 0.5416666666666666, 0.3333333333333333, 0.2708333333333333, 0.25, 0.3125, 0.5, 0.5),
    2: (0.5729166666666666, 0.25, 0.5416666666666666, 0.3854166666666667, 0.25, 0.34375, 0.3958333333333333, 0.5729166666666666, 0.5625),
}


def outlet_incoming_mass(h):
    return G.LIP * np.abs(h.W_read).sum(axis=0)


def recurrent_mass(h):
    """Big-lake incoming mass that is not W_read."""
    return G.LIP * (
        np.abs(h.bridge).sum(axis=0) + np.abs(h.W_bb).sum(axis=1) + np.abs(h.A_b).sum(axis=0)
    )


def _freeze_bias(h):
    h.b_o[:] = 0.0


def _strip_big_dale(h):
    h.A_b[:] = 0.0
    h.b_ib[:] = 0.0


def cap_recurrent(h, limit=REC_CAP):
    rec = recurrent_mass(h)
    if np.all(rec <= limit + 1e-12):
        return False
    factor = np.minimum(1.0, limit / np.maximum(rec, 1e-12))
    h.bridge *= factor[None, :]
    h.W_bb *= np.minimum(factor[:, None], factor[None, :])
    h.W_bb = _sym(h.W_bb)
    h.A_b *= factor[None, :]
    h.A_b = np.maximum(h.A_b, 0.0)
    return True


def project_split(h):
    _mask_h(h)
    fired = bool(H.project_hier(h))
    _mask_h(h)
    h.W_read -= h.W_read.mean(axis=1, keepdims=True)
    _freeze_bias(h)
    fired = cap_recurrent(h) or fired
    hold_outlet_budget(h, target=OUTLET_BUDGET, cap=FREE_CAP)
    _freeze_bias(h)
    return fired


def project_small_only(h):
    _strip_big_dale(h)
    _mask_h(h)
    fired = bool(H.project_hier(h))
    _mask_h(h)
    _strip_big_dale(h)
    return fired


def build(rng, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    h = H.build_hier(rng)
    h.m27_arm = arm
    if arm == ARM1:
        h.W_read = H._scale(P.balanced_outlet_weights(h.nb, h.no), P.READ_BUDGET)
        _freeze_bias(h)
        project_split(h)
    else:
        project_small_only(h)
    return h


def ep_step(h, features, y, **kwargs):
    if h.m27_arm == ARM2:
        _strip_big_dale(h)
    info = H.ep_step_hier(h, features, y, **kwargs)
    if h.m27_arm == ARM1:
        if info.get("accepted"):
            info["projected"] = bool(project_split(h)) or bool(info.get("projected"))
        _freeze_bias(h)
    else:
        if info.get("accepted"):
            info["projected"] = bool(project_small_only(h)) or bool(info.get("projected"))
        else:
            _strip_big_dale(h)
    return info


def constraint_residual(h):
    mo = outlet_incoming_mass(h)
    rec = recurrent_mass(h)
    return {
        "wread_row_abs_max": float(np.max(np.abs(h.W_read.sum(axis=1)))),
        "bias_abs_max": float(np.max(np.abs(h.b_o))),
        "outlet_mass_max": float(mo.max(initial=0.0)),
        "outlet_mass": [float(v) for v in mo],
        "recurrent_mass_max": float(rec.max(initial=0.0)),
        "a_b_abs_max": float(np.max(np.abs(h.A_b))) if h.A_b.size else 0.0,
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
