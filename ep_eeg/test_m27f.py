"""Math checks for M27F. No EEG."""
from pathlib import Path

import numpy as np

from ep_eeg import m27f_core as M


def test_split_budget_holds_at_init_and_after_a_step():
    h = M.build(np.random.default_rng(0), M.ARM1)
    assert np.all(h.b_o == 0.0)
    assert np.max(np.abs(h.W_read.sum(1))) < 1e-8
    assert float(M.recurrent_mass(h).max()) <= M.REC_CAP + 1e-8
    assert M.mass_max(h) <= M.FREE_CAP + 1e-8
    assert abs(float(M.outlet_incoming_mass(h).max()) - M.OUTLET_BUDGET) < 1e-6
    h.bridge *= 4.0
    h.W_bb *= 4.0
    h.A_b *= 4.0
    h.b_o[:] = np.array([0.02, -0.01, 0.03, -0.04])
    M.project_split(h)
    assert np.all(h.b_o == 0.0)
    assert np.max(np.abs(h.W_read.sum(1))) < 1e-7
    assert float(M.recurrent_mass(h).max()) <= M.REC_CAP + 1e-6
    assert M.mass_max(h) <= M.FREE_CAP + 1e-6
    feat = np.random.default_rng(0).normal(size=(16, 22))
    y = np.tile(np.arange(4), 4)
    step = M.ep_step(h, feat, y, tol=1e-5, budget=600)
    assert step["accepted"]
    assert np.all(h.b_o == 0.0)
    assert np.max(np.abs(h.W_read.sum(1))) < 1e-6
    assert float(M.recurrent_mass(h).max()) <= M.REC_CAP + 1e-6
    assert M.mass_max(h) <= M.FREE_CAP + 1e-6
    for li in range(3):
        outside = np.ones(12, dtype=bool)
        outside[li * 4:(li + 1) * 4] = False
        assert np.all(h.A_s[li, outside] == 0)


def test_small_lake_dale_removes_big_lake_inhibition():
    h = M.build(np.random.default_rng(1), M.ARM2)
    assert np.all(h.A_b == 0.0) and np.all(h.b_ib == 0.0)
    assert M.mass_max(h) <= M.FREE_CAP + 1e-8
    assert np.any(h.A_s > 0.0)
    feat = np.random.default_rng(1).normal(size=(16, 22))
    y = np.tile(np.arange(4), 4)
    step = M.ep_step(h, feat, y, tol=1e-5, budget=600)
    assert step["accepted"]
    assert np.all(h.A_b == 0.0) and np.all(h.b_ib == 0.0)
    assert M.mass_max(h) <= M.FREE_CAP + 1e-6
    for li in range(3):
        outside = np.ones(12, dtype=bool)
        outside[li * 4:(li + 1) * 4] = False
        assert np.all(h.A_s[li, outside] == 0)


def test_locked_comparators_and_the_bar():
    assert abs(M.BAR - 0.5284722222222222) < 1e-15
    assert abs(float(np.mean(M.C_SEED[0])) - 0.3402777777777778) < 1e-15
    assert abs(float(np.mean(M.HIER_SEED[0])) - 0.3784722222222222) < 1e-15
    assert abs(float(np.mean(M.C_SEED[1])) - 0.2916666666666667) < 1e-15
    assert abs(float(np.mean(M.HIER_SEED[1])) - 0.3865740740740741) < 1e-15
    assert abs(float(np.mean(M.C_SEED[2])) - 0.34953703703703703) < 1e-15
    assert abs(float(np.mean(M.HIER_SEED[2])) - 0.4305555555555556) < 1e-15
    def row(acc, mass=0.9):
        return {"acc": acc, "settle_rate": 1.0, "rejected_trials": 0, "free_mass_max": mass}
    good = [row(0.55), row(0.53), row(0.52)]
    assert M.promote_arm(M.ARM1, good)["promote"]
    assert M.promote_arm(M.ARM2, good)["promote"]
    assert not M.promote_arm(M.ARM1, [row(0.51), row(0.51), row(0.51)])["promote"]
    assert not M.promote_arm(M.ARM2, [row(0.60, mass=1.1), row(0.60), row(0.60)])["promote"]


def test_sources_do_not_name_the_holdout_loader():
    root = Path(__file__).resolve().parent
    for name in ("m27f_core.py", "m27f.py"):
        text = (root / name).read_text()
        assert "load_e_session" not in text
        assert "load_subject_gate" not in text
        assert "EPEEG_GATE" not in text
