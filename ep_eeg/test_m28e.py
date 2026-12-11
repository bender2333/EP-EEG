"""M28E harness. No session is loaded."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg.m20d import build
from ep_eeg.m21e import certificate_now, symmetry_gap
from ep_eeg.m22e import ALPHA_HALF
from ep_eeg.m27e import BANDS4
from ep_eeg.m28e import (
    ARM_4, ARM_6, BANDS6, BASELINE, PROMOTE_AT, SOFT_AT, bands_of, prepare,
)


def test_no_e_loader():
    path = Path(__file__).resolve().parent / "m28e.py"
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


def test_lines_and_bands():
    assert PROMOTE_AT == BASELINE + 0.025
    assert SOFT_AT == BASELINE + 0.015
    assert bands_of(ARM_4) == BANDS4
    assert BANDS6 == tuple((8.0 + 4.0 * i, 12.0 + 4.0 * i) for i in range(6))
    g4 = prepare(1, 0, ARM_4)
    g6 = prepare(1, 0, ARM_6)
    assert g4["ns"] == 88 and g6["ns"] == 132
    assert g4["alpha"] == ALPHA_HALF and g6["alpha"] == ALPHA_HALF
    assert g4["big"].shape == (3, 4) and g6["big"].shape == (3, 4)
    for g in (g4, g6):
        g["leak"] = np.ones(g["n"])
        assert symmetry_gap(g) == 0.0
        assert certificate_now(g).get("certified")
    plain = build("spatial_hier", 21100)
    # free weights are the spatial hierarchy, shifted by the extra sources
    assert g6["small"][0, 0] == int(plain["small"][0, 0]) + 22 * 5
