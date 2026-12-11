"""Structural checks for M22G. They do not load a session."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg.m22g import (
    HIDDEN_BUDGET, RHO_CAP, WTA_BUDGET, build_wta_laplacian, build_wta_raw,
    common_fraction, free_row_mass, paley_read_signs, _block,
)


def test_no_e_loader():
    tree = ast.parse(Path(__file__).with_name("m22g.py").read_text())
    bad = ("load_e_session", "load_subject_gate", "EPEEG_GATE")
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
    for token in bad:
        assert token not in names and token not in constants


def test_paley_columns():
    S = paley_read_signs()
    assert S.shape == (12, 4)
    assert np.allclose(S.sum(0), 0.0)
    assert np.allclose(S.T @ S, 12 * np.eye(4))


def test_raw_wta_is_negative_symmetric_and_under_the_cap():
    import cadence as cd
    g = build_wta_raw()
    Mtx = _block(g, g["out"], g["out"])
    off = Mtx[~np.eye(4, dtype=bool)]
    assert np.all(off < 0.0)
    assert np.allclose(Mtx, Mtx.T)
    assert common_fraction(_block(g, g["small"].ravel(), g["out"])) <= 1e-12
    assert free_row_mass(g) <= RHO_CAP + 1e-8
    cert = cd.certificate(g["lr"].brain, sources=range(g["ns"]))
    sym = cd.ep_structure(g["lr"].brain, fixed_inputs=range(g["ns"]))
    assert cert.certified
    assert sym.free_asymmetry <= 1e-12
    assert HIDDEN_BUDGET == 0.10 and WTA_BUDGET == 0.30


def test_laplacian_wta_readout_sums_to_zero():
    import cadence as cd
    g = build_wta_laplacian(21000)
    Mtx = _block(g, g["big"].ravel(), g["out"])
    assert Mtx.shape == (12, 4)
    assert np.allclose(Mtx.sum(0), 0.0, atol=1e-8)
    assert common_fraction(Mtx) <= 1e-8
    off = _block(g, g["out"], g["out"])
    assert np.all(off[~np.eye(4, dtype=bool)] < 0.0)
    assert free_row_mass(g) <= RHO_CAP + 1e-8
    cert = cd.certificate(g["lr"].brain, sources=range(g["ns"]))
    assert cert.certified
    from ep_eeg.m21e import symmetry_gap
    assert symmetry_gap(g) == 0.0
