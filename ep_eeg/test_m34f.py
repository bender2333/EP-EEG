"""Structure checks for M34F. No EEG."""
from pathlib import Path

import numpy as np

from ep_eeg import m34f as M


def test_the_pre_cue_term_is_the_log_of_the_mean_block_power():
    sig = np.zeros((22, 500))
    sig[0, :125] = 2.0
    got = M.mean_block_power(sig, start=0, car=True)
    offset = 2.0 / 22.0
    first = np.full(22, offset ** 2)
    first[0] = (2.0 - offset) ** 2
    expect = first / 4.0
    assert np.allclose(got, expect)
    imagery = np.log(1e-12 + np.array([[[4.0, 9.0], [1.0, 1.0]]]))
    rest = np.log(1e-12 + np.array([[4.0, 1.0]]))
    out = M.erd(imagery, rest)
    assert np.allclose(out[0, 0], [0.0, np.log(1e-12 + 9.0) - np.log(1e-12 + 1.0)])
    assert np.allclose(out[0, 1, 0], np.log(1e-12 + 1.0) - np.log(1e-12 + 4.0))


def test_the_slow_carry_and_the_gate_are_the_preregistered_numbers():
    assert abs(M.ALPHA_SLOW - np.exp(-1.0 / 8.0)) < 1e-15
    assert abs(M.GATE - 0.7916666666666666) < 1e-15
    assert abs(M.SCREEN_BASE - 0.78125) < 1e-15
    assert float(M.ALPHA_SLOW ** 10) > 0.2
    assert float(np.exp(-0.5) ** 10) < 0.01


def test_sources_do_not_name_the_holdout_loader():
    text = Path(__file__).with_name("m34f.py").read_text()
    assert "load_e_session" not in text
    assert "load_subject_gate" not in text
    assert "EPEEG_GATE" not in text
