"""Structure checks for M31F. No EEG."""
from pathlib import Path

import numpy as np

from ep_eeg import m31f as M


def test_a_lake_does_not_scale_another_lake():
    feat = np.zeros((1, 1, 4))
    feat[0, 0, 0] = 2.0
    owners = np.array([0, 0, 1, 1])
    got = M._pools(feat, owners)
    assert abs(float(got[0, 0, 0]) - 2.0 / np.sqrt(3.0)) < 1e-12
    assert got[0, 0, 2] == 0.0 and got[0, 0, 3] == 0.0


def test_a_band_does_not_scale_another_band():
    feat = np.zeros((2, 4))
    feat[:, 0] = 3.0
    got = M.per_band(feat, n_ch=2)
    assert abs(float(got[0, 0]) - 3.0 / np.sqrt(1.0 + 4.5)) < 1e-12
    assert np.allclose(got[:, 2:], 0.0)


def test_gates_use_the_unrounded_baselines():
    assert abs(M.GATE1 - 0.6886111111111112) < 1e-15
    assert abs(M.GATE2 - 0.716388888888889) < 1e-12
    assert abs(float(np.mean(M.M28E_SEED[0])) - 0.5902777777777778) < 1e-15
    assert abs(float(np.mean([np.mean(M.M28E_SEED[s]) for s in (0, 1, 2)])) - 0.5825617283950617) < 1e-15


def test_sources_do_not_name_the_holdout_loader():
    text = Path(__file__).with_name("m31f.py").read_text()
    assert "load_e_session" not in text
    assert "load_subject_gate" not in text
    assert "EPEEG_GATE" not in text
