"""M31H harness. Structural checks do not load a session."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg.m21e import certificate_now
from ep_eeg.m28h import car_matrix
from ep_eeg.m30h import tangent_step
from ep_eeg.m31h import ARM_2, ARM_7, BANDS7, BARS, THETA, bands_of, prepare, u_of


def test_no_e_loader():
    tree = ast.parse((Path(__file__).resolve().parent / "m31h.py").read_text())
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


def test_budgets_lines_and_seven_bands():
    assert abs(500 * THETA[ARM_2] - 6.0) < 1e-12
    assert abs(1500 * THETA[ARM_7] - 6.0) < 1e-12
    assert abs(THETA[ARM_2] / 3e-3 - 4.0) < 1e-12
    assert abs(THETA[ARM_7] / 1e-3 - 4.0) < 1e-12
    assert abs(BARS[ARM_2]["line"] - (BARS[ARM_2]["baseline"] + 0.025)) < 1e-15
    assert abs(BARS[ARM_7]["line"] - (BARS[ARM_7]["baseline"] + 0.010)) < 1e-15
    assert abs(BARS[ARM_7]["baseline"] - 0.7291666666666666) < 1e-15
    assert u_of(ARM_2) == 500 and u_of(ARM_7) == 1500
    assert bands_of(ARM_2) == ((8.0, 12.0), (13.0, 30.0))
    assert BANDS7[0] == (4.0, 8.0) and BANDS7[-1] == (28.0, 32.0) and len(BANDS7) == 7
    assert all(abs((hi - lo) - 4.0) < 1e-15 for lo, hi in BANDS7)


def test_larger_angle_stays_on_the_sphere():
    rng = np.random.default_rng(2)
    W = car_matrix()
    G = rng.normal(size=(22, 22)) * 80.0
    step, scale, med = tangent_step(G, W, 1.2e-2)
    assert scale > 0 and abs(med - 1.2e-2) < 1e-9
    assert np.max(np.abs(np.sum(step * W, axis=1))) < 1e-8
    g = prepare(1, 0, ARM_7)
    assert g["ns"] == 154 and g["theta"] == 4e-3 and len(g["Ws"]) == 7
    g["leak"] = np.ones(g["n"])
    assert certificate_now(g).get("certified")
    assert symmetry_gap_ok(g)


def symmetry_gap_ok(g):
    from ep_eeg.m21e import symmetry_gap
    return symmetry_gap(g) == 0.0
