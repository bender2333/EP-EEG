"""M32H harness. Structural checks do not load a session."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg.m32h import (
    ARM_FREEZE, ARM_SLOW, BASELINE, FREEZE_AT, PROMOTE_AT, THETA, U, frozen_after,
)


def test_no_e_loader():
    tree = ast.parse((Path(__file__).resolve().parent / "m32h.py").read_text())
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


def test_schedules_and_line():
    assert U == 1500 and FREEZE_AT == 500
    assert abs(U * THETA[ARM_SLOW] - 1.5) < 1e-12
    assert abs(FREEZE_AT * THETA[ARM_FREEZE] - 1.5) < 1e-12
    assert abs(THETA[ARM_SLOW] - 1e-3) < 1e-15
    assert abs(THETA[ARM_FREEZE] - 3e-3) < 1e-15
    assert abs(PROMOTE_AT - (BASELINE + 0.010)) < 1e-15
    assert abs(BASELINE - 0.7291666666666666) < 1e-15
    assert frozen_after(ARM_FREEZE, 499) is False
    assert frozen_after(ARM_FREEZE, 500) is True
    assert frozen_after(ARM_SLOW, 1500) is False
