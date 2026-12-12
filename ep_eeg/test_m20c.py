"""M20C structural checks. They do not load a session."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg.m20c import ARM_CAR, ARM_CSP, BANDS8, BASELINE, PROMOTE_AT, build_csp
from ep_eeg.m21e import certificate_now, symmetry_gap
from ep_eeg.m27e import build_bands


def test_no_e_loader():
    path = Path(__file__).resolve().parent / "m20c.py"
    tree = ast.parse(path.read_text())
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            names.add(node.module or "")
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
    for bad in ("load_e_session", "load_subject_gate", "holdout", "EPEEG_GATE", "make_synthetic"):
        assert bad not in names


def test_bands_and_line():
    assert BANDS8 == tuple((float(lo), float(lo + 4)) for lo in range(4, 36, 4))
    assert PROMOTE_AT == BASELINE + 0.015
    assert abs(PROMOTE_AT - 0.6886111111111112) < 1e-15
    assert ARM_CAR.startswith("m27e_8band_car")
    assert ARM_CSP.startswith("m27e_8band_train_csp")


def test_graphs_are_certified_and_symmetric():
    car = build_bands(21000, 8)
    car["leak"] = np.ones(car["n"], float)
    assert car["ns"] == 22 * 8
    assert certificate_now(car).get("certified")
    assert symmetry_gap(car) == 0.0
    csp = build_csp(21000)
    csp["leak"] = np.ones(csp["n"], float)
    assert csp["ns"] == 32
    assert certificate_now(csp).get("certified")
    assert symmetry_gap(csp) == 0.0
    pre, post = csp["pre"], csp["post"]
    assert not np.any((pre < 32) & (post < 32))
