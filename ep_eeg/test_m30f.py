"""Structure checks for M30F. No EEG."""
from pathlib import Path

import numpy as np

from ep_eeg import m30f as M


def test_combo_uses_the_private_readout_and_sigma_one():
    g = M.P.prepare(1, 0, M.P.ARM1)
    read = g["path"] == M.D.PATHS["read"]
    lateral = g["path"] == M.P.LATERAL
    assert int(read.sum()) == 24
    assert int(lateral.sum()) == 12
    assert np.allclose(np.asarray(g["lr"].brain.efficacy, float)[lateral], -0.08)
    assert M.E.symmetry_gap(g) == 0.0
    window = np.ones((1, 4))
    assert np.allclose(M.P.divisive_norm(window), 1.0 / np.sqrt(2.0))
    assert abs(M.PROMOTE_AT - 0.6886111111111112) < 1e-15
    assert abs(M.M27E_MEAN - 0.5609567901234568) < 1e-15


def test_crown_rule():
    assert M.crown(0.57, {"win": 9, "loss": 0, "p": 0.00390625})
    assert not M.crown(0.5609567901234568, {"win": 9, "loss": 0, "p": 0.01})
    assert M.crown(0.57, {"win": 6, "loss": 0, "p": 0.2})
    assert not M.crown(0.57, {"win": 6, "loss": 1, "p": 0.2})
    assert not M.crown(0.55, {"win": 9, "loss": 0, "p": 0.01})


def test_sources_do_not_name_the_holdout_loader():
    text = Path(__file__).with_name("m30f.py").read_text()
    assert "load_e_session" not in text
    assert "load_subject_gate" not in text
    assert "EPEEG_GATE" not in text
