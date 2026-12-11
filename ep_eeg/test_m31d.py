"""M31D harness. Structural checks do not load a session."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg.m27e import BANDS4
from ep_eeg.m31d import ACC_PROMOTE, M28E_SCREEN, REPRO, cosine_factor, promotes


def test_no_e_loader():
    tree = ast.parse((Path(__file__).resolve().parent / "m31d.py").read_text())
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


def test_schedule_and_lines():
    assert BANDS4 == ((4.0, 8.0), (8.0, 12.0), (13.0, 20.0), (20.0, 30.0))
    assert cosine_factor(1) == 1.0 and cosine_factor(500) == 1.0
    assert abs(cosine_factor(1500) - 0.1) < 1e-12
    assert cosine_factor(1000) < 1.0 and cosine_factor(1000) > 0.1
    assert abs(M28E_SCREEN - 0.701388888888889) < 1e-15
    assert abs(ACC_PROMOTE - (M28E_SCREEN + 0.015)) < 1e-15
    assert REPRO[1] == 0.5520833333333334
    assert promotes(ACC_PROMOTE, symmetry=[0.0, 0.0, 0.0])
    assert not promotes(ACC_PROMOTE, repro=False, symmetry=[0.0, 0.0, 0.0])
    assert not promotes(M28E_SCREEN, symmetry=[0.0, 0.0, 0.0])


def test_config_accepts_a_new_learning_rate():
    from dataclasses import replace
    from ep_eeg.m28e import ARM_4, prepare
    g = prepare(1, 0, ARM_4)
    eta0 = float(g["lr"].config.eta)
    bias0 = float(g["lr"].config.eta_bias)
    g["lr"].config = replace(g["lr"].config, eta=eta0 * 0.1, eta_bias=bias0 * 0.1)
    assert abs(g["lr"].config.eta - eta0 * 0.1) < 1e-15
    assert abs(g["lr"].config.eta_bias - bias0 * 0.1) < 1e-15
