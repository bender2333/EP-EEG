"""Math checks for M22F. No EEG."""
from pathlib import Path

import numpy as np

from ep_eeg import m22f_core as H


def test_shared_bias_is_one_increment():
    net = H.build(np.random.default_rng(0), "dale_shared_bias_op")
    before = np.array(net.b_r, copy=True)
    w_before = np.array(net.W_big, copy=True)
    info = H.shared_bias(net, np.zeros((8, 4)))
    assert np.allclose(net.b_r - before, info["delta"])
    assert info["delta"] == H.ETA_SHARED * H.TARGET
    assert np.allclose(net.W_big, w_before)
    assert net.gamma == 0.0 and net.A_big.shape[1] == 12


def test_intrinsic_bias_pulls_the_hot_cell_down_slowly():
    net = H.build(np.random.default_rng(1), "dale_intrinsic_homeostasis")
    net.ema_r = np.full(4, H.TARGET)
    hot = np.tile(np.array([0.9, 0.2, 0.2, 0.2]), (16, 1))
    before = np.array(net.b_r, copy=True)
    info = H.intrinsic_bias(net, hot)
    # One hot batch moves the EMA only 1%.
    assert info["ema"][0] < 0.25
    assert info["delta"][0] < 0
    assert np.all(info["delta"][1:] == 0) or np.all(np.abs(info["delta"][1:]) < abs(info["delta"][0]))
    step = net.b_r - before
    assert step[0] < 0 and abs(step[0]) < 0.01


def test_ep_step_keeps_the_mass_cap_and_skips_synaptic_scaling():
    rng = np.random.default_rng(2)
    net = H.build(rng, "dale_shared_bias_op")
    # Integrator block is not uniformly rescaled by a readout setpoint.
    x = rng.normal(size=(8, 32, 22))
    y = rng.integers(0, 4, size=8)
    info = H.ep_step(net, x, y, tol=1e-5, budget=800)
    assert "setpoint" not in info
    assert max(float(np.max(m)) for m in __import__("ep_eeg.m21f_core", fromlist=["incoming_mass"]).incoming_mass(net)[:5]) <= 0.90 + 1e-6


def test_promotion_bar():
    good = [{"acc": 0.50, "settle_rate": 1.0, "rejected_trials": 0},
            {"acc": 0.49, "settle_rate": 1.0, "rejected_trials": 0},
            {"acc": 0.47, "settle_rate": 1.0, "rejected_trials": 0}]
    assert H.promote(good)["promote"]
    assert not H.promote([dict(r, acc=0.40) for r in good])["promote"]
    assert not H.promote([dict(good[0], settle_rate=0.0, rejected_trials=96), good[1], good[2]])["promote"]
    assert abs(H.C_SCREEN_MEAN - 0.45486111111111116) < 1e-15
    assert abs(H.SPATIAL_HIER_MEAN - 0.5034722222222222) < 1e-15


def test_sources_do_not_name_the_holdout_loader():
    root = Path(__file__).resolve().parent
    for name in ("m22f_core.py", "m22f.py"):
        text = (root / name).read_text()
        assert "load_e_session" not in text
        assert "load_subject_gate" not in text
        assert "EPEEG_GATE" not in text
