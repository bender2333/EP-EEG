"""M30D harness. Structural checks do not load a session."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg.m27e import BANDS4
from ep_eeg.m30d import ARM1_LINE, ARM2_LINE, M28D_MEAN, M28E_SCREEN, arm2_freeze, promotes


def test_no_e_loader():
    tree = ast.parse((Path(__file__).resolve().parent / "m30d.py").read_text())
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


def test_certified_four_bands_and_lines():
    assert BANDS4 == ((4.0, 8.0), (8.0, 12.0), (13.0, 20.0), (20.0, 30.0))
    assert abs(M28E_SCREEN - 0.701388888888889) < 1e-15
    assert abs(ARM2_LINE - (M28E_SCREEN + 0.015)) < 1e-15
    assert abs(ARM1_LINE - 0.6886111111111112) < 1e-15
    slopes = [0.2, 0.2, 0.2]
    sym = [0.0, 0.0, 0.0]
    assert promotes(ARM1_LINE, ARM1_LINE, slopes=slopes, symmetry=sym)
    assert not promotes(M28D_MEAN, ARM1_LINE, slopes=slopes, symmetry=sym)


def _rec(acc, slope=0.2, crashed=False, cert=True, sym=0.0):
    return {"test": {"acc": acc}, "small_slope": slope, "symmetry_gap": sym,
            "train": {"crashed": crashed, "certified_end": cert}}


def test_arm2_freeze_rule():
    above = [_rec(0.70), _rec(0.70), _rec(0.70)]
    tied = [_rec(0.6875), _rec(0.6875), _rec(0.6875)]
    below = [_rec(0.65), _rec(0.65), _rec(0.65)]
    assert arm2_freeze(above) == 250
    assert arm2_freeze(tied) == 500
    assert arm2_freeze(below) == 500
    bad = [_rec(0.8), _rec(0.8, crashed=True), _rec(0.8)]
    assert arm2_freeze(bad) == 500
    assert arm2_freeze(above[:2]) == 500
