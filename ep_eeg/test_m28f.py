"""Structure checks for M28F. No EEG."""
from pathlib import Path

import numpy as np

from ep_eeg import m28f as M


def test_lateral_edges_are_symmetric_and_under_the_cap():
    g = M.prepare(1, 0, M.ARM1)
    lateral = g["path"] == M.LATERAL
    eff = np.asarray(g["lr"].brain.efficacy, float)
    assert int(lateral.sum()) == 12
    assert np.allclose(eff[lateral], -M.GAMMA)
    out = set(int(i) for i in np.asarray(g["out"]).ravel())
    for a, b in zip(g["pre"][lateral], g["post"][lateral]):
        assert int(a) in out and int(b) in out and int(a) != int(b)
    assert M.E.symmetry_gap(g) == 0.0
    assert float(M.free_incoming(g).max()) <= M.FREE_CAP + 1e-8
    assert np.all(g["lr"].brain.bias[np.asarray(g["out"]).ravel()] == 0.0)
    # A learned edge cannot pull the fixed coupling off -gamma or through the cap.
    eff = eff.copy()
    read = g["path"] == M.D.PATHS["read"]
    eff[read] *= 5.0
    eff[lateral] = -1.0
    M._install(g, eff, np.asarray(g["lr"].brain.bias, float))
    M.enforce(g)
    eff = np.asarray(g["lr"].brain.efficacy, float)
    assert np.allclose(eff[lateral], -M.GAMMA)
    assert float(M.free_incoming(g).max()) <= M.FREE_CAP + 1e-6
    assert M.E.symmetry_gap(g) == 0.0


def test_arm2_centers_only_the_outlet_bias():
    g = M.prepare(1, 0, M.ARM2)
    bias = np.asarray(g["lr"].brain.bias, float).copy()
    out = np.asarray(g["out"]).ravel()
    bias[out] = np.array([0.2, -0.1, 0.4, 0.1])
    other = int(np.asarray(g["big"]).ravel()[0])
    bias[other] = 0.7
    M._install(g, np.asarray(g["lr"].brain.efficacy, float), bias)
    M.enforce(g)
    got = np.asarray(g["lr"].brain.bias, float)
    assert abs(float(got[out].sum())) < 1e-12
    assert np.allclose(got[out] - got[out].mean(), np.array([0.2, -0.1, 0.4, 0.1]) - 0.15)
    assert got[other] == 0.7
    assert np.allclose(np.asarray(g["lr"].brain.efficacy, float)[g["path"] == M.LATERAL], -M.GAMMA)


def test_promotion_line_and_locked_means():
    assert abs(M.PROMOTE_AT - 0.6534722222222222) < 1e-15
    assert abs(float(np.mean(M.M26E_SEED[0])) - 0.5046296296296295) < 1e-15
    assert abs(float(np.mean(M.M26E_SEED[1])) - 0.5405092592592592) < 1e-15
    assert abs(float(np.mean(M.M26E_SEED[2])) - 0.5219907407407408) < 1e-15
    assert abs(float(np.mean([np.mean(M.M26E_SEED[s]) for s in (0, 1, 2)])) - 0.5223765432098766) < 1e-15


def test_sources_do_not_name_the_holdout_loader():
    text = Path(__file__).with_name("m28f.py").read_text()
    assert "load_e_session" not in text
    assert "load_subject_gate" not in text
    assert "EPEEG_GATE" not in text
