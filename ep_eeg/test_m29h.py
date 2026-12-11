"""M29H harness. Structural checks do not load a session."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg.m26e import EPS
from ep_eeg.m28h import _log_jac, car_matrix
from ep_eeg.m29h import (
    ABS_S_MAX, ARM_1500, ARM_500, BARS, NORM_TOL, project_rows, row_angles, u_of,
)


def test_no_e_loader():
    tree = ast.parse((Path(__file__).resolve().parent / "m29h.py").read_text())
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


def test_lines_and_car_row_norm():
    assert abs(BARS[ARM_500]["line"] - (BARS[ARM_500]["baseline"] + 0.025)) < 1e-15
    assert abs(BARS[ARM_1500]["line"] - (BARS[ARM_1500]["baseline"] + 0.015)) < 1e-15
    assert abs(BARS[ARM_1500]["line"] - 0.6886111111111112) < 1e-15
    assert abs(BARS[ARM_500]["line"] - 0.6534722222222222) < 1e-15
    assert u_of(ARM_500) == 500 and u_of(ARM_1500) == 1500
    assert ABS_S_MAX == 2.0 and NORM_TOL == 1e-8
    W = car_matrix()
    norms = np.linalg.norm(W, axis=1)
    exact = np.sqrt(231.0 / 242.0)
    assert np.allclose(norms, exact)
    assert np.allclose(norms, norms[0])


def test_radial_growth_is_a_dc_shift_and_the_sphere_removes_it():
    w = np.array([0.8, -0.3, 0.2, 0.1])
    x = np.array([0.4, -0.7, 0.2, 0.5])
    p = float(w @ x) ** 2
    assert p > 1e-3
    for a in (3.0, 12.0, 40.0):
        shift = np.log(EPS + (a * float(w @ x)) ** 2) - np.log(EPS + p)
        assert abs(shift - 2.0 * np.log(a)) < 1e-8
    rng = np.random.default_rng(0)
    X = rng.normal(size=(6, 125, 22))
    W = car_matrix()
    blown = W * np.linspace(2.0, 30.0, 22)[:, None]
    target = np.linalg.norm(W, axis=1)
    proj, restored = project_rows(blown, target, W)
    assert restored == 0
    assert np.allclose(np.linalg.norm(proj, axis=1), target)
    assert np.allclose(proj, W)
    assert row_angles(proj, W)["max"] == 0.0
    z0, _ = _log_jac(W, X, np.zeros(22), np.ones(22))
    zb, _ = _log_jac(blown, X, np.zeros(22), np.ones(22))
    zp, _ = _log_jac(proj, X, np.zeros(22), np.ones(22))
    assert np.allclose(zp, z0)
    assert np.max(np.abs(zb - z0)) > 1.0
    dead = W.copy()
    dead[4] = 0.0
    restored_w, n = project_rows(dead, target, W)
    assert n == 1 and np.allclose(restored_w[4], W[4])
    assert np.max(np.abs(np.linalg.norm(restored_w, axis=1) - target)) <= NORM_TOL
