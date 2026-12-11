"""Structure checks for M36F. No EEG."""
from pathlib import Path

import numpy as np

from ep_eeg import m36f as M


def test_distance_to_the_same_log_is_zero_and_a_shift_is_the_frobenius_norm():
    eye = np.eye(3)
    logs = np.stack([eye, eye])
    proto = eye.reshape(1, 3, 3)
    assert np.allclose(M.frobenius_distance(logs, proto), 0.0)
    shifted = eye + np.diag([1.0, 0.0, 0.0])
    got = M.frobenius_distance(shifted, proto)
    assert abs(float(np.asarray(got).reshape(-1)[0]) - 1.0) < 1e-12
    cov = np.stack([eye * 2, eye * 2, eye * 2])
    logged = M.sym_log(M.shrink(cov))
    assert logged.shape == (3, 3, 3)


def test_the_sign_flip_of_a_constant_gap_uses_two_of_512_patterns():
    diff = np.ones(9)
    out = M.sign_flip(diff)
    assert abs(out["p"] - 2 / 512) < 1e-15
    assert out["win"] == 9 and out["loss"] == 0
    assert M.N_SRC[M.ARM1] == 32 and M.N_SRC[M.ARM2] == 88
    assert len(M.BANDS8) == 8 and M.BANDS8[0] == (4.0, 8.0) and M.BANDS8[-1] == (32.0, 36.0)


def test_sources_do_not_name_the_holdout_loader():
    text = Path(__file__).with_name("m36f.py").read_text()
    assert "load_e_session" not in text
    assert "load_subject_gate" not in text
    assert "EPEEG_GATE" not in text
