"""M34H harness. Structural checks do not load a session."""
import ast
import hashlib
from pathlib import Path

import numpy as np

from ep_eeg.m28h import _log_jac
from ep_eeg.m30h import tangent_step
from ep_eeg.m33h import laplacian_matrix, row_normalize
from ep_eeg.m28h import car_matrix
from ep_eeg.m34h import (
    ARM_CSP, ARM_PLANE, BANDS8, FILTER_FILE, FILTER_SHA256, M21C, M21C_MEAN,
    M32E, M32E_MEAN, N_SRC, PLANE_LINE, THETA, U, plane_basis, plane_tangent,
    retract_plane, sign_flip,
)


def test_no_e_loader():
    tree = ast.parse((Path(__file__).resolve().parent / "m34h.py").read_text())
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


def test_lines_budgets_and_published_means():
    assert U == 1500 and N_SRC == 64 and len(BANDS8) == 8
    assert abs(PLANE_LINE - 0.7391666666666666) < 1e-15
    assert abs(U * THETA[ARM_PLANE] - 1.5) < 1e-12
    assert abs(U * THETA[ARM_CSP] - 0.75) < 1e-12
    ema = np.stack([M21C[s] for s in (0, 1, 2)])
    dual = np.stack([M32E[s] for s in (0, 1, 2)])
    assert abs(float(ema.mean()) - M21C_MEAN) < 1e-15
    assert abs(float(dual.mean()) - M32E_MEAN) < 1e-15


def test_plane_step_stays_on_the_circle_and_ignores_the_normal():
    car = row_normalize(car_matrix())
    lap = row_normalize(laplacian_matrix())
    u1, u2 = plane_basis(car, lap)
    rng = np.random.default_rng(0)
    normal = rng.normal(size=car.shape)
    normal -= np.sum(normal * u1, axis=1)[:, None] * u1
    normal -= np.sum(normal * u2, axis=1)[:, None] * u2
    assert np.max(np.abs(plane_tangent(normal, car, u1, u2))) < 1e-8
    gt = plane_tangent(u2, car, u1, u2)
    step, _scale, ang = tangent_step(gt, car, THETA[ARM_PLANE])
    assert abs(ang - THETA[ARM_PLANE]) < 1e-9
    moved, nrest = retract_plane(car + step, u1, u2, car)
    assert nrest == 0
    assert np.max(np.abs(np.linalg.norm(moved, axis=1) - 1.0)) < 1e-12
    assert np.max(np.abs(np.sum(moved * normal, axis=1))) < 1e-8


def test_sign_flip_is_exact():
    assert sign_flip(np.ones(9))["p"] == 2.0 / 512.0
    assert sign_flip(np.zeros(9))["p"] == 1.0
    mixed = np.array([1.0, 1, 1, 1, 1, 1, 1, -1, 0])
    got = sign_flip(mixed)
    assert got["win"] == 7 and got["loss"] == 1 and got["tie"] == 1
    assert 0.0 < got["p"] < 1.0


def test_published_filter_hashes_and_log_jacobian():
    with np.load(FILTER_FILE) as z:
        for subject, digest in FILTER_SHA256.items():
            raw = np.ascontiguousarray(z[f"A{subject:02d}"])
            assert raw.shape == (8, 8, 22)
            assert hashlib.sha256(raw.tobytes()).hexdigest() == digest
    rng = np.random.default_rng(1)
    W = rng.normal(size=(8, 22))
    W /= np.linalg.norm(W, axis=1)[:, None]
    x = rng.normal(size=(4, 125, 22))
    z, jac = _log_jac(W, x, np.zeros((4, 8)), np.ones(8))
    eps = 1e-6
    Wp = W.copy()
    Wp[0, 0] += eps
    zp, _ = _log_jac(Wp, x, np.zeros((4, 8)), np.ones(8))
    assert np.max(np.abs((zp - z)[:, 0] / eps - jac[:, 0, 0])) < 1e-4
