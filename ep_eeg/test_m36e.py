"""M36E harness. No session is loaded."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg.m35e import NEIGHBORS as N35
from ep_eeg.m36e import (
    ARM_WTA, GAMMA, M35_GRAND, NEIGHBORS, RHO_CAP, WTA_BUDGET, apply_wta, car, paley_read_signs, sign_flip,
)
from ep_eeg.m21c import build_sources
from ep_eeg import m21e as E


def test_no_e_loader_and_the_readout_balances():
    path = Path(__file__).resolve().parent / "m36e.py"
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
    assert NEIGHBORS == N35
    assert GAMMA == 0.05 and WTA_BUDGET == 0.30 and RHO_CAP == 0.80
    assert M35_GRAND == 0.683641975308642
    signs = paley_read_signs()
    assert signs.shape == (12, 4)
    assert np.allclose(signs.sum(axis=0), 0.0)
    field = np.ones((2, 22, 8))
    assert np.allclose(car(field), 0.0)
    g = apply_wta(build_sources(21000, 64))
    g["leak"] = np.ones(g["n"], float)
    assert g["ns"] == 64
    assert E.symmetry_gap(g) == 0.0
    from ep_eeg.m36e import free_row_mass
    assert free_row_mass(g) <= RHO_CAP + 1e-8
    assert E.certificate_now(g).get("certified")
    wta = g["path"] == 6
    assert np.all(np.asarray(g["lr"].brain.efficacy, float)[wta] < 0)
    assert sign_flip(np.ones(9))["p"] == 2 / 512
    assert sign_flip(np.zeros(9))["p"] == 1.0
    assert ARM_WTA.startswith("m36e_")
