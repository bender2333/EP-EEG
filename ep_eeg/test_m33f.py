"""Structure checks for M33F. No EEG."""
from pathlib import Path

import numpy as np

from ep_eeg import m33f as M


def test_one_block_mean_is_the_log_power_of_that_block():
    sig = np.zeros((22, 500))
    sig[0, :125] = 2.0
    got = M.block_vector([sig], start=0, n_blocks=4, block=125)
    offset = 2.0 / 22.0
    first0 = np.log(1e-12 + (2.0 - offset) ** 2)
    first_other = np.log(1e-12 + offset ** 2)
    quiet = np.log(1e-12)
    expect = np.full(22, (first_other + 3.0 * quiet) / 4.0)
    expect[0] = (first0 + 3.0 * quiet) / 4.0
    assert np.allclose(got, expect)


def test_the_baseline_updates_after_the_trial_and_can_come_from_another_trace():
    imagery = np.zeros((2, 2, 1))
    imagery[0] = 4.0
    imagery[1, 0] = 0.0
    imagery[1, 1] = 2.0
    rest = np.array([[1.0], [3.0]])
    val_i = np.zeros((1, 2, 1))
    val_i[0] = 10.0
    val_r = np.array([[7.0]])
    train, val, stats = M.causal_contrast(imagery, val_i, rest, val_r, lam=0.5)
    mu0 = float(np.asarray(stats["mean"]).reshape(-1)[0])
    sigma = float(np.asarray(stats["std"]).reshape(-1)[0])
    assert abs(mu0 - 2.0) < 1e-12
    assert np.allclose(train[0], (4.0 - mu0) / sigma)
    mu1 = 0.5 * mu0 + 0.5 * 1.0
    assert np.allclose(train[1, 0], (0.0 - mu1) / sigma)
    assert np.allclose(train[1, 1] - train[1, 0], 2.0 / sigma)
    mu2 = 0.5 * mu1 + 0.5 * 3.0
    assert np.allclose(val[0], (10.0 - mu2) / sigma)


def test_the_gate_is_the_written_0_74_and_the_locked_means_stay_put():
    assert M.GATE == 0.74
    assert abs(M.LAM - 0.05) < 1e-15
    assert abs(float(np.mean([np.mean(M.M28[s]) for s in (0, 1, 2)])) - 0.5825617283950617) < 1e-12
    assert abs(float(np.mean([np.mean(M.M29[s]) for s in (0, 1, 2)])) - 0.6107253086419753) < 1e-12


def test_sources_do_not_name_the_holdout_loader():
    text = Path(__file__).with_name("m33f.py").read_text()
    assert "load_e_session" not in text
    assert "load_subject_gate" not in text
    assert "EPEEG_GATE" not in text
