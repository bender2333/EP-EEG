"""Math checks for M25F. No EEG."""
from pathlib import Path

import numpy as np

from ep_eeg import m25f_core as M


def test_wsr_columns_stay_zero_sum_and_the_readout_stays_isolated():
    rng = np.random.default_rng(0)
    net = M.build_arm1(rng)
    assert np.max(np.abs(net.W_sr.sum(0))) < 1e-8
    assert np.all(net.W_big[:4] == 0) and np.all(net.W_big[:, :4] == 0)
    assert M.mass_max(net) <= M.FREE_CAP + 1e-8
    common = np.ones((6, net.W_sr.shape[0]))
    assert np.max(np.abs(common @ net.W_sr)) < 1e-8
    x = rng.normal(size=(8, 32, 22))
    y = rng.integers(0, 4, size=8)
    info = M.ep_step_arm1(net, x, y, tol=1e-5, budget=600)
    assert info["accepted"]
    assert np.max(np.abs(net.W_sr.sum(0))) < 1e-8
    assert np.all(net.W_big[:4] == 0) and np.all(net.W_big[:, :4] == 0)
    assert M.mass_max(net) <= M.FREE_CAP + 1e-6
    assert np.any(net.b_r != 0)
    net.W_sr += 3.0
    M.project_arm1(net)
    assert np.max(np.abs(net.W_sr.sum(0))) < 1e-8
    assert M.mass_max(net) <= M.FREE_CAP + 1e-6


def test_outlet_rows_and_biases_stay_zero_sum():
    h = M.build_arm2(np.random.default_rng(1))
    assert np.max(np.abs(h.W_read.sum(1))) < 1e-8
    assert abs(float(h.b_o.sum())) < 1e-8
    assert np.allclose(h.W_bb, h.W_bb.T)
    assert not hasattr(h, "W_read_back")
    signs = np.sign(h.W_read)
    for column in range(4):
        assert np.sum(signs[:, column] > 0) == np.sum(signs[:, column] < 0)
    common = np.ones((5, h.nb))
    current = common @ h.W_read
    assert np.max(np.abs(current.sum(1))) < 1e-8
    assert M.mass_max(h) <= M.FREE_CAP + 1e-8
    for li in range(3):
        outside = np.ones(12, dtype=bool)
        outside[li * 4:(li + 1) * 4] = False
        assert np.all(h.A_s[li, outside] == 0)
    feat = np.random.default_rng(1).normal(size=(16, 22))
    y = np.tile(np.arange(4), 4)
    step = M.ep_step_arm2(h, feat, y, tol=1e-5, budget=600)
    assert step["accepted"]
    assert np.max(np.abs(h.W_read.sum(1))) < 1e-7
    assert abs(float(h.b_o.sum())) < 1e-8
    assert np.allclose(h.W_bb, h.W_bb.T)
    assert M.mass_max(h) <= M.FREE_CAP + 1e-6
    h.W_read += np.linspace(-1.0, 2.0, 4)
    h.b_o += np.array([1.0, -2.0, 0.5, 3.0])
    M.project_arm2(h)
    assert np.max(np.abs(h.W_read.sum(1))) < 1e-7
    assert abs(float(h.b_o.sum())) < 1e-8
    assert M.mass_max(h) <= M.FREE_CAP + 1e-6


def test_init_pattern_is_the_preregistered_one():
    raw = M.balanced_outlet_weights()
    assert np.allclose(raw.sum(1), 0.0)
    assert np.allclose(raw.sum(0), 0.0)
    assert np.allclose(raw[0], [1, 1, -1, -1])
    assert np.allclose(raw[3], [-1, -1, 1, 1])


def test_promotion_thresholds():
    def row(acc, mass=0.9):
        return {"acc": acc, "settle_rate": 1.0, "rejected_trials": 0, "free_mass_max": mass}
    assert abs(M.ARM2_BAR - 0.5284722222222222) < 1e-15
    assert M.promote_arm(M.ARM1, [row(0.50), row(0.49), row(0.47)])["promote"]
    assert not M.promote_arm(M.ARM1, [row(0.40), row(0.40), row(0.40)])["promote"]
    assert M.promote_arm(M.ARM2, [row(0.55), row(0.53), row(0.52)])["promote"]
    assert not M.promote_arm(M.ARM2, [row(0.51), row(0.51), row(0.51)])["promote"]
    assert not M.promote_arm(M.ARM2, [row(0.60, mass=1.1), row(0.60), row(0.60)])["promote"]


def test_sources_do_not_name_the_holdout_loader():
    root = Path(__file__).resolve().parent
    for name in ("m25f_core.py", "m25f.py"):
        text = (root / name).read_text()
        assert "load_e_session" not in text
        assert "load_subject_gate" not in text
        assert "EPEEG_GATE" not in text
