"""M28D harness. Structural checks do not load a session."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg import m20d as D
from ep_eeg.m26e import EPS
from ep_eeg.m28d import (
    ACC_PROMOTE, ARMS, FREEZE_AT, M27E_SCREEN, OUTLET_FACTOR, SLOPE_CHECK, SPECS,
    car_matrix, critical_delta, logpower_and_jac, promotes, raw_logpower, scale_outlet,
)


def test_no_e_loader():
    tree = ast.parse((Path(__file__).resolve().parent / "m28d.py").read_text())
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


def test_promotion_line():
    assert abs(ACC_PROMOTE - (M27E_SCREEN + 0.015)) < 1e-15
    assert abs(M27E_SCREEN - 0.6736111111111112) < 1e-15
    slopes = [0.2, 0.2, 0.2]
    assert promotes(ACC_PROMOTE, slopes=slopes, symmetry=[0.0, 0.0, 0.0])
    assert not promotes(ACC_PROMOTE, slopes=slopes, symmetry=[0.0, 1e-9, 0.0])
    assert not promotes(ACC_PROMOTE, slopes=[0.2, SLOPE_CHECK, 0.2], symmetry=[0.0, 0.0, 0.0])
    assert not promotes(M27E_SCREEN, slopes=slopes, symmetry=[0.0, 0.0, 0.0])
    assert FREEZE_AT == 500 and OUTLET_FACTOR == 4.0
    assert set(ARMS) == set(SPECS)
    assert not SPECS["m27e_per_lake_gain_critical_period_u1500"]["outlet"]
    assert SPECS["m27e_per_lake_gain_critical_period_out4x_u1500"]["outlet"]


def test_car_logpower_matches_the_average_reference():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3, 125, 22))
    W = car_matrix()
    beta = x + 0.1
    raw = raw_logpower(W, x, beta)
    for part, block in ((raw[:, :22], x), (raw[:, 22:], beta)):
        car = block - block.mean(axis=-1, keepdims=True)
        expect = np.log(EPS + np.mean(car * car, axis=1))
        assert np.allclose(part, expect)
    _, jac = logpower_and_jac(W, x, np.ones(22))
    assert jac.shape == (3, 22, 22)


def test_masks():
    path = np.array([
        D.PATHS["sense"], D.PATHS["local_s"], D.PATHS["bridge"],
        D.PATHS["local_b"], D.PATHS["read"],
    ])
    edges = np.arange(1, 6, dtype=float)
    bias = np.arange(1, 7, dtype=float)
    e, b = critical_delta(edges, bias, path, np.array([4]))
    assert np.allclose(e, [0, 0, 3, 4, 5])
    assert np.allclose(b, [0, 0, 0, 0, 5, 0])
    e4, b4 = scale_outlet(e, b, path, np.array([4]), 4.0)
    assert np.allclose(e4, [0, 0, 3, 4, 20])
    assert np.allclose(b4, [0, 0, 0, 0, 20, 0])
