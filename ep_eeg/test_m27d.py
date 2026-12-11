"""M27D harness. Structural checks do not load a session."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg import m20d as D
from ep_eeg.m27d import (
    ACC_PROMOTE, ARMS, BIG_LDA_CHECK, FREEZE_AT, M25_PER_LAKE, OUTLET_FACTOR,
    SLOPE_CHECK, SPECS, critical_delta, promotes, scale_outlet,
)


def test_no_e_loader():
    tree = ast.parse((Path(__file__).resolve().parent / "m27d.py").read_text())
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


def test_promotion_and_the_m25_anchor():
    assert SPECS["spatial_hier_learnable_front_per_lake_gain_out4x"]["U"] == 500
    assert SPECS["spatial_hier_learnable_front_per_lake_gain_critical_period"]["U"] == 1500
    assert FREEZE_AT == 500 and OUTLET_FACTOR == 4.0 and BIG_LDA_CHECK == 0.71875
    assert M25_PER_LAKE == {1: 0.5, 3: 0.625, 8: 0.4375}
    slopes = [0.2, 0.2, 0.2]
    assert promotes(ACC_PROMOTE, slopes=slopes)
    assert not promotes(ACC_PROMOTE, slopes=[0.2, SLOPE_CHECK, 0.2])
    assert not promotes(ACC_PROMOTE, slopes=slopes, repro_ok=False)
    assert not promotes(ACC_PROMOTE, certified=False, slopes=slopes)
    assert set(ARMS) == set(SPECS)


def test_outlet_factor_touches_only_readout():
    path = np.array([D.PATHS["sense"], D.PATHS["bridge"], D.PATHS["read"], D.PATHS["local_b"], D.PATHS["read"]])
    edges = np.ones(5)
    bias = np.ones(6)
    out = np.array([4, 5])
    e, b = scale_outlet(edges, bias, path, out)
    assert np.allclose(e, [1, 1, 4, 1, 4])
    assert np.allclose(b, [1, 1, 1, 1, 4, 4])
    assert np.allclose(edges, 1) and np.allclose(bias, 1)


def test_critical_period_keeps_big_lake_bridge_and_outlet():
    path = np.array([
        D.PATHS["sense"], D.PATHS["local_s"], D.PATHS["bridge"],
        D.PATHS["local_b"], D.PATHS["read"],
    ])
    edges = np.arange(1, 6, dtype=float)
    bias = np.arange(1, 7, dtype=float)
    e, b = critical_delta(edges, bias, path, np.array([4]))
    assert np.allclose(e, [0, 0, 3, 4, 5])
    assert np.allclose(b, [0, 0, 0, 0, 5, 0])
