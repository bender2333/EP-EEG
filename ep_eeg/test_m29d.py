"""M29D harness. Structural checks do not load a session."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg.m28d import car_matrix
from ep_eeg.m29d import ACC_PROMOTE, ARMS, M27E_SCREEN, SPECS, norm_report, promotes, renorm


def test_no_e_loader():
    tree = ast.parse((Path(__file__).resolve().parent / "m29d.py").read_text())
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
    assert abs(M27E_SCREEN - 0.6736111111111112) < 1e-15
    assert abs(ACC_PROMOTE - 0.6886111111111112) < 1e-15
    slopes = [0.2, 0.2, 0.2]
    assert promotes(ACC_PROMOTE, slopes=slopes, symmetry=[0.0, 0.0, 0.0])
    assert not promotes(0.6875, slopes=slopes, symmetry=[0.0, 0.0, 0.0])
    assert SPECS["m27e_critical_period_frob_w_u1500"] == "frob"
    assert SPECS["m27e_critical_period_row_norm_w_u1500"] == "row"
    assert set(ARMS) == set(SPECS)


def test_renorm_keeps_the_initial_scale_and_the_new_direction():
    W0 = car_matrix()
    direction = np.random.default_rng(0).normal(size=W0.shape)
    grown = direction * 7.0
    frob = renorm(grown, W0, "frob")
    assert abs(np.linalg.norm(frob) - np.linalg.norm(W0)) < 1e-8
    assert np.allclose(frob / np.linalg.norm(frob), grown / np.linalg.norm(grown))
    rows = renorm(grown, W0, "row")
    assert np.allclose(np.linalg.norm(rows, axis=1), np.linalg.norm(W0, axis=1))
    for i in range(len(rows)):
        assert np.allclose(rows[i] / np.linalg.norm(rows[i]), grown[i] / np.linalg.norm(grown[i]))
    report = norm_report(rows, W0)
    assert abs(report["row_ratio_min"] - 1.0) < 1e-8
    assert abs(report["row_ratio_max"] - 1.0) < 1e-8
