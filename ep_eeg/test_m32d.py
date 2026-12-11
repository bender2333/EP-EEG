"""M32D harness. The certificate check builds a graph and does not load a session."""
import ast
from pathlib import Path

from ep_eeg.m21e import certificate_now, symmetry_gap
from ep_eeg.m29e import BANDS7
from ep_eeg.m32d import (
    ARM1_LINE, ARM2_LINE, M28E_SCREEN, M29E_SCREEN, N_PER, REPRO,
    build_wide_bands, promotes,
)


def test_no_e_loader():
    tree = ast.parse((Path(__file__).resolve().parent / "m32d.py").read_text())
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


def test_lines_and_published_checkpoints():
    assert abs(M28E_SCREEN - 0.701388888888889) < 1e-15
    assert abs(ARM1_LINE - (M28E_SCREEN + 0.015)) < 1e-15
    assert abs(M29E_SCREEN - 0.7291666666666666) < 1e-15
    assert abs(ARM2_LINE - (M29E_SCREEN + 0.010)) < 1e-15
    assert REPRO[500][1] == 0.5520833333333334
    assert REPRO[1000][1] == 0.6145833333333334
    assert REPRO[1500][8] == 0.75
    assert promotes(ARM1_LINE, ARM1_LINE, symmetry=[0.0, 0.0, 0.0])
    assert not promotes(ARM1_LINE, ARM1_LINE, repro=False, symmetry=[0.0, 0.0, 0.0])
    assert not promotes(M29E_SCREEN, ARM2_LINE, symmetry=[0.0, 0.0, 0.0])


def test_wide_seven_band_is_certified_and_symmetric():
    g = build_wide_bands(21000 + 100, len(BANDS7), n_per=N_PER)
    assert g["ns"] == 22 * 7
    assert g["small"].shape == (3, N_PER)
    assert g["big"].shape == (3, N_PER)
    g["leak"] = __import__("numpy").ones(g["n"], float)
    cert = certificate_now(g)
    assert cert["certified"]
    assert symmetry_gap(g) == 0.0
