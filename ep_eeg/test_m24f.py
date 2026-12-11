"""Math checks for M24F. No EEG."""
from pathlib import Path

import numpy as np

from ep_eeg import m24f_core as H


def test_readout_recurrence_stays_zero():
    rng = np.random.default_rng(0)
    net = H.build_arm1(rng)
    assert np.all(net.W_big[:4, :] == 0) and np.all(net.W_big[:, :4] == 0)
    x = rng.normal(size=(8, 32, 22))
    y = rng.integers(0, 4, size=8)
    info = H.ep_step_arm1(net, x, y, tol=1e-5, budget=600)
    assert info["accepted"]
    assert np.all(net.W_big[:4] == 0) and np.all(net.W_big[:, :4] == 0)
    assert np.any(net.b_r != 0)


def test_hier_dale_does_not_touch_outlets_and_stays_under_the_cap():
    h = H.build_hier(np.random.default_rng(1))
    assert np.all(np.diag(h.bridge) > 0)
    assert np.all(h.A_s >= 0) and np.all(h.A_b >= 0)
    for li in range(3):
        outside = np.ones(12, dtype=bool)
        outside[li * 4:(li + 1) * 4] = False
        assert np.all(h.A_s[li, outside] == 0)
    assert H.mass_max(h) <= H.FREE_CAP + 1e-8
    feat = np.random.default_rng(1).normal(size=(16, 22))
    info = H.condition_hier(h, feat)
    assert info["v_rms_median"] > 0
    y = np.tile(np.arange(4), 4)
    step = H.ep_step_hier(h, feat, y, tol=1e-5, budget=600)
    assert step["accepted"]
    assert H.mass_max(h) <= H.FREE_CAP + 1e-6
    for li in range(3):
        outside = np.ones(12, dtype=bool)
        outside[li * 4:(li + 1) * 4] = False
        assert np.all(h.A_s[li, outside] == 0)


def test_promotion_thresholds():
    def row(acc, mass=0.9):
        return {"acc": acc, "settle_rate": 1.0, "rejected_trials": 0, "free_mass_max": mass}
    good1 = [row(0.50), row(0.49), row(0.47)]
    assert H.promote_arm(H.ARM1, good1)["promote"]
    assert not H.promote_arm(H.ARM1, [row(0.40), row(0.40), row(0.40)])["promote"]
    assert abs(H.ARM2_BAR - 0.5284722222222222) < 1e-15
    good2 = [row(0.55), row(0.53), row(0.52)]
    assert H.promote_arm(H.ARM2, good2)["promote"]
    assert not H.promote_arm(H.ARM2, [row(0.51), row(0.51), row(0.51)])["promote"]
    bad = [row(0.60, mass=1.1), row(0.60), row(0.60)]
    assert not H.promote_arm(H.ARM2, bad)["promote"]


def test_sources_do_not_name_the_holdout_loader():
    root = Path(__file__).resolve().parent
    for name in ("m24f_core.py", "m24f.py"):
        text = (root / name).read_text()
        assert "load_e_session" not in text
        assert "load_subject_gate" not in text
        assert "EPEEG_GATE" not in text
