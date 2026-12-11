"""M23D harness. Structural checks do not load a session."""
import ast
import inspect
from pathlib import Path

import numpy as np

from ep_eeg import m20d as D
from ep_eeg.m22d import train as wide_train
from ep_eeg.m23d import (
    ACC_PROMOTE, A01_SMALL_LDA_AT_20, CRASH_S, SPATIAL_HIER_SCREEN, ARMS,
    build_front, car_matrix, front_direction, powers, promotes, rms_mom_step, _phases,
)


def test_no_e_loader():
    path = Path(__file__).resolve().parent / "m23d.py"
    tree = ast.parse(path.read_text())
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


def test_car_init_matches_the_fixed_square_mean():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(5, 32, 22))
    p, jac = powers(car_matrix(), x)
    fixed = D.square_pool(x.reshape(5, 1, 32, 22))[:, 0, :]
    assert p.shape == (5, 22)
    assert jac.shape == (5, 22, 22)
    assert np.allclose(p, fixed)


def test_front_step_is_finite_and_rms_mom_moves_w():
    g = build_front(3)
    rng = np.random.default_rng(1)
    x = rng.normal(size=(16, 32, 22))
    y = np.tile(np.arange(4), 4)
    p, jac = powers(g["W"], x)
    D.condition_sensory(g, p, cap=D.SENSE_CAP)
    assert D.certificate(g)["certified"]
    free, nudged, opposite = _phases(g, D.drive_of(g, p), y)
    delta = front_direction(g, jac, free, nudged, opposite)
    assert delta.shape == (22, 22)
    assert np.isfinite(delta).all()
    W2, vel = rms_mom_step(delta, g["W"], np.zeros_like(g["W"]))
    assert W2.shape == g["W"].shape
    assert np.isfinite(W2).all()
    assert not np.allclose(W2, g["W"])
    assert np.isfinite(vel).all()


def test_promotion_and_timeout_are_the_preregistered_cuts():
    assert CRASH_S == 8.0
    assert A01_SMALL_LDA_AT_20 == 0.5729166666666666
    assert abs(ACC_PROMOTE - (SPATIAL_HIER_SCREEN + 0.03)) < 1e-15
    assert promotes(ACC_PROMOTE)
    assert not promotes(ACC_PROMOTE - 1e-4)
    assert "band_hier_wide_uncapped_u500" in ARMS
    assert "spatial_hier_learnable_front_rmsmom" in ARMS
    assert inspect.signature(wide_train).parameters["crash_s"].default == 2.0
