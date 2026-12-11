"""M37D harness. The T-val path does not load an E session."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg.m37d import ARM_EA, ARM_EP, GAMMAS, LINE, M37_LINE, choose_gamma, whitener


def test_constants_and_ties_prefer_published_gamma():
    assert GAMMAS == (0.02, 0.05, 0.10, 0.20)
    assert abs(LINE - 0.7141203703703703) < 1e-15
    assert abs(M37_LINE - 0.7102623456790123) < 1e-15
    assert ARM_EP == "m37d_ep_cv_gamma_on_m38e"
    assert ARM_EA == "m37d_aligned_rcsp_on_m38e"
    assert choose_gamma({0.02: 0.5, 0.05: 0.5, 0.10: 0.5, 0.20: 0.5}) == 0.05
    assert choose_gamma({0.02: 0.8, 0.05: 0.2, 0.10: 0.8, 0.20: 0.1}) == 0.02


def test_identity_covariance_whitens_to_itself():
    eye = np.eye(22)
    got = whitener(eye)
    assert np.allclose(got, eye)
    assert np.allclose(got @ eye @ got.T, eye)


def test_gamma_selection_does_not_name_the_e_loader():
    tree = ast.parse((Path(__file__).resolve().parent / "m37d.py").read_text())
    selected = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "select_gamma":
            selected = node
    assert selected is not None
    names = set()
    for node in ast.walk(selected):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
    assert "load_e_session" not in names
