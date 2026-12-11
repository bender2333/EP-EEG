"""M26D harness. Structural checks do not load a session."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg import m20d as D
from ep_eeg.m23d import build_front, powers
from ep_eeg.m24d import cache_previous
from ep_eeg.m25d import adapt_sense
from ep_eeg.m26d import ACC_PROMOTE, ALPHA, ARMS, M23E_SCREEN, SLOPE_CHECK, SPECS, promotes


def test_no_e_loader():
    tree = ast.parse((Path(__file__).resolve().parent / "m26d.py").read_text())
    names, constants = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            names.add(node.module or "")
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            constants.add(node.value)
    for name in ("load_e_session", "load_subject_gate", "holdout", "EPEEG_GATE"):
        assert name not in names and name not in constants


def test_arms_and_promotion():
    assert set(ARMS) == set(SPECS)
    assert SPECS["spatial_hier_learnable_front_per_lake_gain_rms2"] == {"U": 500, "target": 2.0, "carry": False}
    assert SPECS["spatial_hier_learnable_front_per_lake_gain_carry_u1500"]["U"] == 1500
    assert SPECS["spatial_hier_learnable_front_per_lake_gain_carry_u1500"]["target"] == 1.0
    assert abs(ALPHA - np.exp(-0.5)) < 1e-15
    assert abs(M23E_SCREEN - 0.5659722222222222) < 1e-15
    slopes = [0.2, 0.2, 0.2]
    assert promotes(ACC_PROMOTE, slopes=slopes)
    assert not promotes(ACC_PROMOTE, certified=False, slopes=slopes)
    assert not promotes(ACC_PROMOTE, slopes=[0.2, SLOPE_CHECK, 0.2])
    assert not promotes(ACC_PROMOTE - 1e-3, slopes=slopes)


def test_target_two_scales_each_lake_and_leaves_W():
    g = build_front(4)
    rng = np.random.default_rng(4)
    x = rng.normal(size=(32, 32, 22))
    p = powers(g["W"], x)[0]
    D.condition_sensory(g, p, cap=D.SENSE_CAP)
    held = np.array(g["W"])
    info = adapt_sense(g, p, 2.0, per_lake=True)
    assert np.allclose(g["W"], held)
    assert all(abs(s - 2.0) < 1e-6 for s in info["scales"])
    assert all(abs(v - 2.0) < 1e-6 for v in info["rms_per_lake"])


def test_trial_start_reads_zeros_across_eleven_subwindows():
    cache = np.arange(22, dtype=float).reshape(11, 2)
    h = cache_previous(cache, [0, 1, 10])
    assert np.allclose(h[0], 0)
    assert np.allclose(h[1], cache[0])
    assert np.allclose(h[2], cache[9])
