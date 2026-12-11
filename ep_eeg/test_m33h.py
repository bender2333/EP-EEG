"""M33H harness. Structural checks do not load a session."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg.m30h import M28E, tangent_rows, tangent_step
from ep_eeg.m31h import M29E
from ep_eeg.m33h import (
    ABS_S_MAX, ARM_CAR, ARM_CSD, LINES, M31E, M31_SCREEN, M29_SCREEN, NEIGHBORS,
    N_BANDS, THETA, U, initial_W, laplacian_matrix, row_normalize,
)
from ep_eeg.m28h import car_matrix


def test_no_e_loader():
    tree = ast.parse((Path(__file__).resolve().parent / "m33h.py").read_text())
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


def test_lines_budget_and_published_vectors():
    assert U == 1500 and N_BANDS == 7 and ABS_S_MAX == 1.0
    assert abs(U * THETA - 1.5) < 1e-12
    assert abs(LINES[ARM_CAR] - (M29_SCREEN + 0.010)) < 1e-15
    assert abs(LINES[ARM_CSD] - (M31_SCREEN + 0.010)) < 1e-15
    assert abs(M29_SCREEN - 0.7291666666666666) < 1e-15
    assert abs(M31_SCREEN - 0.7569444444444445) < 1e-15
    stacked = np.stack([M31E[s] for s in (0, 1, 2)])
    assert abs(float(stacked.mean()) - 0.6126543209876544) < 1e-15
    assert abs(float(np.mean([M31E[0][0], M31E[0][2], M31E[0][7]])) - M31_SCREEN) < 1e-15
    assert abs(float(np.mean(np.stack([M29E[s] for s in (0, 1, 2)]))) - 0.6107253086419753) < 1e-15
    assert abs(float(np.mean(np.stack([M28E[s] for s in (0, 1, 2)]))) - 0.5825617283950617) < 1e-15


def test_laplacian_matches_hjorth_and_rows_are_unit():
    assert len(NEIGHBORS) == 22
    for i, nbrs in enumerate(NEIGHBORS):
        assert i not in nbrs
        for j in nbrs:
            assert i in NEIGHBORS[j]
    rng = np.random.default_rng(0)
    seg = rng.normal(size=(5, 22, 9))
    ref = np.empty_like(seg)
    for i, nbrs in enumerate(NEIGHBORS):
        ref[:, i] = seg[:, i] - seg[:, list(nbrs)].mean(axis=1)
    L = laplacian_matrix()
    got = np.einsum("ij,njt->nit", L, seg)
    assert np.max(np.abs(got - ref)) < 1e-12
    x = np.transpose(seg, (0, 2, 1))
    v = np.einsum("cj,btj->btc", L, x)
    assert np.max(np.abs(np.transpose(v, (0, 2, 1)) - ref)) < 1e-12
    for arm in (ARM_CAR, ARM_CSD):
        W = initial_W(arm)
        assert W.shape == (22, 22)
        assert np.max(np.abs(np.linalg.norm(W, axis=1) - 1.0)) < 1e-12
    car = row_normalize(car_matrix())
    raw = car_matrix()
    cos = np.sum(car * raw, axis=1) / (np.linalg.norm(raw, axis=1) * np.linalg.norm(car, axis=1))
    assert np.min(cos) > 1.0 - 1e-12


def test_pooled_gradient_takes_one_angle():
    rng = np.random.default_rng(1)
    W = row_normalize(rng.normal(size=(22, 22)))
    deltas = [rng.normal(size=(22, 22)) for _ in range(7)]
    pooled = np.sum(np.stack(deltas, 0), axis=0)
    summed_tan = np.sum(np.stack([tangent_rows(d, W) for d in deltas], 0), axis=0)
    assert np.max(np.abs(summed_tan - tangent_rows(pooled, W))) < 1e-10
    _step, _scale, ang = tangent_step(pooled, W, THETA)
    assert abs(ang - THETA) < 1e-9
    _step7, _scale7, ang7 = tangent_step(pooled, W, 7 * THETA)
    assert ang7 > 5 * THETA
