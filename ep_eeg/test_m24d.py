"""M24D harness. Structural checks do not load a session."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg.m23d import car_matrix, powers
from ep_eeg.m24d import (
    ACC_PROMOTE, ALPHA, SLOPE_CHECK, SPATIAL_HIER_SCREEN, ARMS,
    cache_previous, lock_W, promotes, sensory_drive_rms,
)
from ep_eeg.m23d import build_front
from ep_eeg import m20d as D


def test_no_e_loader():
    path = Path(__file__).resolve().parent / "m24d.py"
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


def test_car_and_alpha_and_promotion():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4, 32, 22))
    assert np.allclose(powers(car_matrix(), x)[0], D.square_pool(x.reshape(4, 1, 32, 22))[:, 0])
    assert abs(ALPHA - np.exp(-0.5)) < 1e-15
    assert abs(ACC_PROMOTE - (SPATIAL_HIER_SCREEN + 0.03)) < 1e-15
    assert promotes(ACC_PROMOTE)
    assert not promotes(ACC_PROMOTE, certified=False)
    assert not promotes(ACC_PROMOTE - 1e-3)
    assert SLOPE_CHECK == 0.05
    assert set(ARMS) == {"spatial_hier_learnable_front_normlocked", "bsl_carry_learnable_front_normlocked"}


def test_first_subwindow_reads_zeros():
    cache = np.arange(33 * 2, dtype=float).reshape(33, 2)
    h = cache_previous(cache, [0, 1, 11, 12])
    assert np.allclose(h[0], 0)
    assert np.allclose(h[1], cache[0])
    assert np.allclose(h[2], 0)
    assert np.allclose(h[3], cache[11])


def test_lock_restores_the_training_drive_rms():
    g = build_front(2)
    rng = np.random.default_rng(1)
    x = rng.normal(size=(32, 32, 22))
    p = powers(g["W"], x)[0]
    D.condition_sensory(g, p, cap=D.SENSE_CAP)
    target = sensory_drive_rms(g, p)
    g["W"] = g["W"] * 2.5
    blown = sensory_drive_rms(g, powers(g["W"], x)[0])
    assert blown > target
    info = lock_W(g, x, target)
    assert info["scale"] > 0
    assert abs(info["rms"] - target) / target < 0.05
