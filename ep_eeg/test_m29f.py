"""Structure checks for M29F. No EEG."""
from pathlib import Path

import numpy as np

from ep_eeg import m29f as M


def test_private_readout_is_three_edges_and_lateral_stays_fixed():
    g = M.prepare(1, 0, M.ARM1)
    read = g["path"] == M.D.PATHS["read"]
    lateral = g["path"] == M.LATERAL
    assert int(read.sum()) == 24
    assert int(lateral.sum()) == 12
    eff = np.asarray(g["lr"].brain.efficacy, float)
    assert np.allclose(eff[lateral], -M.GAMMA)
    out = np.asarray(g["out"]).ravel()
    big = np.asarray(g["big"])
    for c in range(4):
        incoming = g["pre"][read & (g["post"] == int(out[c]))]
        assert set(int(v) for v in incoming) == {int(big[lake, c]) for lake in range(3)}
    read_mass = np.bincount(
        g["post"], np.abs(eff) * g["lip"][g["pre"]] * read, minlength=g["n"])
    assert abs(float(read_mass[out].max()) - M.READ_BUDGET) < 1e-6
    assert M.E.symmetry_gap(g) == 0.0
    assert float(M.free_incoming(g).max()) <= M.FREE_CAP + 1e-8
    eff = eff.copy()
    eff[read] *= 8.0
    eff[lateral] = -1.0
    M._install(g, eff, np.asarray(g["lr"].brain.bias, float))
    M.enforce(g)
    eff = np.asarray(g["lr"].brain.efficacy, float)
    assert np.allclose(eff[lateral], -M.GAMMA)
    assert float(M.free_incoming(g).max()) <= M.FREE_CAP + 1e-6
    assert M.E.symmetry_gap(g) == 0.0


def test_divisive_norm_uses_only_the_window_and_sigma_one():
    window = np.ones((2, 11, 4))
    got = M.divisive_norm(window)
    assert np.allclose(got, 1.0 / np.sqrt(2.0))
    x = np.zeros((1, 3))
    x[0, 0] = 3.0
    # mean square is 3, denom is sqrt(1+3)=2, so the nonzero entry is 1.5
    assert abs(float(M.divisive_norm(x)[0, 0]) - 1.5) < 1e-12
    assert abs(M.SIGMA - 1.0) < 1e-15


def test_promotion_line_and_locked_means():
    assert abs(M.PROMOTE_AT - 0.6886111111111112) < 1e-15
    assert abs(float(np.mean(M.M27E_SEED[0])) - 0.556712962962963) < 1e-15
    assert abs(float(np.mean(M.M27E_SEED[1])) - 0.5567129629629629) < 1e-15
    assert abs(float(np.mean(M.M27E_SEED[2])) - 0.5694444444444443) < 1e-15
    assert abs(float(np.mean([np.mean(M.M27E_SEED[s]) for s in (0, 1, 2)])) - 0.5609567901234568) < 1e-15


def test_sources_do_not_name_the_holdout_loader():
    text = Path(__file__).with_name("m29f.py").read_text()
    assert "load_e_session" not in text
    assert "load_subject_gate" not in text
    assert "EPEEG_GATE" not in text
