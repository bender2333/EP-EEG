"""Math checks for M26F. No EEG."""
from pathlib import Path

import numpy as np

from ep_eeg import m26f_core as M


def _common_current(h):
    current = np.ones((4, h.nb)) @ h.W_read
    return current.sum(axis=1)


def test_arm1_keeps_a_zero_bias_and_does_not_restore_wread():
    h = M.build(np.random.default_rng(0), M.ARM1)
    assert np.all(h.b_o == 0.0)
    assert np.max(np.abs(h.W_read.sum(1))) < 1e-8
    assert M.mass_max(h) <= M.FREE_CAP + 1e-8
    assert np.max(np.abs(_common_current(h))) < 1e-7
    before = float(np.sum(np.abs(h.W_read)))
    h.W_read *= 0.01
    h.b_o[:] = np.array([0.02, -0.01, 0.04, -0.03])
    M.project_arm1(h)
    assert np.all(h.b_o == 0.0)
    assert float(np.sum(np.abs(h.W_read))) < before * 0.05
    assert np.max(np.abs(h.W_read.sum(1))) < 1e-8
    feat = np.random.default_rng(0).normal(size=(16, 22))
    y = np.tile(np.arange(4), 4)
    step = M.ep_step(h, feat, y, tol=1e-5, budget=600)
    assert step["accepted"]
    assert np.all(h.b_o == 0.0)
    assert np.max(np.abs(h.W_read.sum(1))) < 1e-7
    assert M.mass_max(h) <= M.FREE_CAP + 1e-6
    assert np.allclose(h.W_bb, h.W_bb.T)


def test_arm2_restores_the_outlet_budget_without_breaking_the_cap():
    h = M.build(np.random.default_rng(1), M.ARM2)
    assert np.all(h.b_o == 0.0)
    assert np.max(np.abs(h.W_read.sum(1))) < 1e-8
    assert M.mass_max(h) <= M.FREE_CAP + 1e-8
    mass = float(M.outlet_incoming_mass(h).max())
    if M.mass_max(h) < M.FREE_CAP - 1e-6:
        assert abs(mass - M.OUTLET_BUDGET) < 1e-6
    else:
        assert mass <= M.OUTLET_BUDGET + 1e-6
    h.W_read *= 1e-3
    h.b_o[:] = np.array([0.03, -0.02, 0.01, -0.04])
    M.project_arm2(h)
    assert np.all(h.b_o == 0.0)
    assert np.max(np.abs(h.W_read.sum(1))) < 1e-7
    assert M.mass_max(h) <= M.FREE_CAP + 1e-6
    restored = float(M.outlet_incoming_mass(h).max())
    assert restored > 0.1
    if M.mass_max(h) < M.FREE_CAP - 1e-4:
        assert abs(restored - M.OUTLET_BUDGET) < 1e-5
    feat = np.random.default_rng(1).normal(size=(16, 22))
    y = np.tile(np.arange(4), 4)
    step = M.ep_step(h, feat, y, tol=1e-5, budget=600)
    assert step["accepted"]
    assert np.all(h.b_o == 0.0)
    assert np.max(np.abs(_common_current(h))) < 1e-6
    assert M.mass_max(h) <= M.FREE_CAP + 1e-6
    for li in range(3):
        outside = np.ones(12, dtype=bool)
        outside[li * 4:(li + 1) * 4] = False
        assert np.all(h.A_s[li, outside] == 0)


def test_promotion_threshold_is_shared():
    def row(acc, mass=0.9):
        return {"acc": acc, "settle_rate": 1.0, "rejected_trials": 0, "free_mass_max": mass}
    assert abs(M.BAR - 0.5284722222222222) < 1e-15
    assert abs(M.OUTLET_BUDGET - 0.50) < 1e-15
    good = [row(0.55), row(0.53), row(0.52)]
    assert M.promote_arm(M.ARM1, good)["promote"]
    assert M.promote_arm(M.ARM2, good)["promote"]
    assert not M.promote_arm(M.ARM2, [row(0.51), row(0.51), row(0.51)])["promote"]
    assert not M.promote_arm(M.ARM1, [row(0.60, mass=1.1), row(0.60), row(0.60)])["promote"]


def test_sources_do_not_name_the_holdout_loader():
    root = Path(__file__).resolve().parent
    for name in ("m26f_core.py", "m26f.py"):
        text = (root / name).read_text()
        assert "load_e_session" not in text
        assert "load_subject_gate" not in text
        assert "EPEEG_GATE" not in text
