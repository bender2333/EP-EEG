"""Math checks for M23F. No EEG."""
from pathlib import Path

import numpy as np

from ep_eeg import m23f_core as H
from ep_eeg.m22f_core import ETA_SHARED, TARGET


def test_ep_does_not_move_readout_bias_except_through_homeostasis():
    rng = np.random.default_rng(0)
    net = H.build(rng, "dale_homeo_only_shared")
    assert np.all(net.b_r == 0) and net.gamma == 0 and net.A_big.shape[1] == 12
    x = rng.normal(size=(8, 32, 22))
    y = rng.integers(0, 4, size=8)
    info = H.ep_step(net, x, y, tol=1e-5, budget=800)
    assert info["accepted"]
    # Shared homeostasis adds one number to every readout bias.
    assert np.allclose(net.b_r, net.b_r[0])
    assert np.allclose(net.b_r, info["bias"]["delta"])
    assert info["bias"]["delta"] == ETA_SHARED * (TARGET - info["bias"]["mean"])


def test_intrinsic_cells_can_differ_and_mass_stays_capped():
    rng = np.random.default_rng(1)
    net = H.build(rng, "dale_homeo_only_intrinsic")
    x = rng.normal(size=(8, 32, 22))
    y = np.array([0, 1, 2, 3, 0, 1, 2, 3])
    info = H.ep_step(net, x, y, tol=1e-5, budget=800)
    assert info["accepted"]
    assert net.ema_r is not None and net.ema_r.shape == (4,)
    from ep_eeg.m21f_core import incoming_mass, FREE_CAP
    assert max(float(np.max(m)) for m in incoming_mass(net)[:5]) <= FREE_CAP + 1e-6


def test_promotion_needs_accuracy_settle_and_mass():
    good = [{"acc": 0.50, "settle_rate": 1.0, "rejected_trials": 0, "free_mass_max": 0.9},
            {"acc": 0.49, "settle_rate": 1.0, "rejected_trials": 0, "free_mass_max": 0.9},
            {"acc": 0.47, "settle_rate": 1.0, "rejected_trials": 0, "free_mass_max": 0.9}]
    assert H.promote(good)["promote"]
    assert not H.promote([dict(r, acc=0.4) for r in good])["promote"]
    assert not H.promote([dict(good[0], rejected_trials=1), good[1], good[2]])["promote"]
    assert not H.promote([dict(good[0], free_mass_max=1.2), good[1], good[2]])["promote"]
    assert abs(H.C_SCREEN_MEAN - 0.45486111111111116) < 1e-15


def test_sources_do_not_name_the_holdout_loader():
    root = Path(__file__).resolve().parent
    for name in ("m23f_core.py", "m23f.py"):
        text = (root / name).read_text()
        assert "load_e_session" not in text
        assert "load_subject_gate" not in text
        assert "EPEEG_GATE" not in text
