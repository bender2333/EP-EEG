"""M25F: remove the common-mode synaptic current into the readouts.

Arm 1 zero-sums each column of the small-lake cross. Arm 2 zero-sums each
big-lake neuron's weights onto the four outlets, and zero-sums the outlet biases.
The same matrix is used in both directions.

Nothing here reads an E session.
"""
from __future__ import annotations

import numpy as np

from ep_eeg import m21f_core as G
from ep_eeg import m24f_core as H
from ep_eeg.m24f_core import _mask_h, _masses, _scale

ARM1 = "dale_wsr_zero_sum"
ARM2 = "spatial_hier_dale_ei_cm_cancel"
ARMS = (ARM1, ARM2)
ARM1_BAR = 0.485
ARM2_BAR = G.SPATIAL_HIER_MEAN + 0.025
FREE_CAP = 0.90
READ_BUDGET = 0.63


def _bases():
    return np.array(
        [
            [1.0, 1.0, -1.0, -1.0],
            [1.0, -1.0, 1.0, -1.0],
            [1.0, -1.0, -1.0, 1.0],
        ],
        dtype=np.float64,
    )


def balanced_outlet_weights(nb=12, no=4):
    """Opposite-sign zero-sum columns. Every row and every column sums to 0."""
    if no != 4:
        raise ValueError("the four outlets use the preregistered 4-column pattern")
    bases = _bases()
    rows = []
    for i in range(nb):
        sign = 1.0 if (i // 3) % 2 == 0 else -1.0
        rows.append(sign * bases[i % 3])
    weights = np.vstack(rows)
    if weights.shape != (nb, no):
        raise RuntimeError("outlet init has the wrong shape")
    return weights


def zero_sum_wsr(net):
    net.W_sr -= net.W_sr.mean(axis=0, keepdims=True)
    return net


def zero_sum_outlets(h):
    h.W_read -= h.W_read.mean(axis=1, keepdims=True)
    h.b_o -= h.b_o.mean()
    return h


def _peak(masses):
    return max(float(np.max(m)) for m in masses)


def _shrink_arm1(net, cap):
    peak = _peak(G.incoming_mass(net)[:5])
    if peak <= cap + 1e-9:
        return False
    scale = cap / peak
    net.W_si *= scale
    net.W_sr *= scale
    net.W_ss *= scale
    net.W_big *= scale
    net.A_small *= scale
    net.A_big *= scale
    return True


def project_arm1(net, cap=FREE_CAP):
    """Mass cap, isolated readout, then zero-sum columns. A uniform shrink
    restores the cap if the column projection increases the incoming mass."""
    H.isolate_readout(net)
    fired = bool(G.project(net, cap=cap))
    H.isolate_readout(net)
    zero_sum_wsr(net)
    fired = _shrink_arm1(net, cap) or fired
    H.isolate_readout(net)
    zero_sum_wsr(net)
    return fired


def _shrink_arm2(h, cap):
    peak = _peak(_masses(h))
    if peak <= cap + 1e-9:
        return False
    scale = cap / peak
    h.bridge *= scale
    h.W_ss *= scale
    h.W_bb *= scale
    h.W_read *= scale
    h.A_s *= scale
    h.A_b *= scale
    return True


def project_arm2(h, cap=FREE_CAP):
    _mask_h(h)
    fired = bool(H.project_hier(h, cap=cap))
    _mask_h(h)
    zero_sum_outlets(h)
    fired = _shrink_arm2(h, cap) or fired
    _mask_h(h)
    zero_sum_outlets(h)
    return fired


def build_arm1(rng):
    net = H.build_arm1(rng)
    project_arm1(net)
    net.m25_arm = ARM1
    return net


def build_arm2(rng):
    h = H.build_hier(rng)
    h.W_read = _scale(balanced_outlet_weights(h.nb, h.no), READ_BUDGET)
    h.b_o[:] = 0.0
    project_arm2(h)
    h.m25_arm = ARM2
    return h


def ep_step_arm1(net, batch, y, **kwargs):
    info = H.ep_step_arm1(net, batch, y, **kwargs)
    if info.get("accepted"):
        info["projected"] = bool(project_arm1(net)) or bool(info.get("projected"))
    return info


def ep_step_arm2(h, features, y, **kwargs):
    info = H.ep_step_hier(h, features, y, **kwargs)
    if info.get("accepted"):
        info["projected"] = bool(project_arm2(h)) or bool(info.get("projected"))
    return info


def constraint_residual(obj):
    if isinstance(obj, H.Hier):
        return {
            "wread_row_abs_max": float(np.max(np.abs(obj.W_read.sum(axis=1)))),
            "bias_sum": float(np.sum(obj.b_o)),
            "wread_col_abs_sum": float(np.sum(np.abs(obj.W_read.sum(axis=0)))),
        }
    return {
        "wsr_col_abs_max": float(np.max(np.abs(obj.W_sr.sum(axis=0)))),
        "wbig_read_abs_max": float(np.max(np.abs(obj.W_big[: obj.n_read]))),
    }


def mass_max(obj):
    return H.mass_max(obj)


def promote_arm(arm, records):
    rows = list(records)
    if len(rows) != 3:
        raise ValueError("the screen gate is the three subjects")
    acc = float(np.mean([r["acc"] for r in rows]))
    settle_ok = all(float(r["settle_rate"]) == 1.0 and int(r["rejected_trials"]) == 0 for r in rows)
    mass_ok = all(float(r["free_mass_max"]) <= FREE_CAP + 1e-8 for r in rows)
    bar = ARM1_BAR if arm == ARM1 else ARM2_BAR
    return {
        "promote": bool(acc >= bar and settle_ok and mass_ok),
        "acc_mean": acc,
        "settle_ok": bool(settle_ok),
        "mass_ok": bool(mass_ok),
        "acc_bar": bar,
        "c_screen_mean": G.C_SCREEN_MEAN,
        "spatial_hier_mean": G.SPATIAL_HIER_MEAN,
    }
