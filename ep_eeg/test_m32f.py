"""Structure checks for M32F. No EEG."""
from pathlib import Path

import numpy as np

from ep_eeg import m32f as M


def test_one_band_and_lake_does_not_scale_its_neighbors():
    # 2 bands x 4 channels. Lakes: channels 0,1 in lake 0 and 2,3 in lake 1.
    owners = np.array([0, 0, 1, 1])
    saved = M.D.lake_of_channel
    M.D.lake_of_channel = lambda: owners
    try:
        feat = np.zeros((1, 8))
        feat[0, 0] = 2.0
        got = M.band_lake(feat, n_ch=4)
    finally:
        M.D.lake_of_channel = saved
    assert abs(float(got[0, 0]) - 2.0 / np.sqrt(3.0)) < 1e-12
    assert got[0, 2] == 0.0
    assert got[0, 4] == 0.0


def test_the_baseline_updates_only_after_the_trial_and_carries_into_validation():
    raw = np.zeros((2, 2, 1))
    raw[0] = 4.0
    raw[1, 0] = 0.0
    raw[1, 1] = 2.0
    val = np.zeros((1, 2, 1))
    val[0] = 10.0
    train, adapted_val, stats = M.causal_adapt(raw, val, lam=0.5)
    mu0 = float(np.asarray(stats["mean"]).reshape(-1)[0])
    sigma = float(np.asarray(stats["std"]).reshape(-1)[0])
    assert abs(mu0 - 2.5) < 1e-12
    assert np.allclose(train[0], (4.0 - mu0) / sigma)
    mu1 = 0.5 * mu0 + 0.5 * 4.0
    assert np.allclose(train[1, 0], (0.0 - mu1) / sigma)
    assert np.allclose(train[1, 1] - train[1, 0], 2.0 / sigma)
    mu2 = 0.5 * mu1 + 0.5 * 1.0
    assert np.allclose(adapted_val[0], (10.0 - mu2) / sigma)


def test_the_gate_is_the_unrounded_four_band_mean_plus_0_015():
    assert abs(M.GATE - 0.716388888888889) < 1e-12
    assert abs(M.LAM - 0.05) < 1e-15


def test_sources_do_not_name_the_holdout_loader():
    text = Path(__file__).with_name("m32f.py").read_text()
    assert "load_e_session" not in text
    assert "load_subject_gate" not in text
    assert "EPEEG_GATE" not in text
