"""M36D harness. Does not load a session."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg.m36d import (
    ARM_CV, ARM_RCSP, BETA, GAMMA_R, GAMMAS, LINE, choose_gamma, mix_prior, trace_norm,
)
from ep_eeg.m36e import GAMMA


def test_no_e_loader_and_the_grid_is_fixed():
    tree = ast.parse((Path(__file__).resolve().parent / "m36d.py").read_text())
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
    assert GAMMAS == (0.0, 0.01, 0.05, 0.15)
    assert abs(BETA - 0.15) < 1e-15 and abs(GAMMA_R - 0.02) < 1e-15
    assert abs(LINE - 0.7102623456790123) < 1e-15
    assert ARM_CV == "m36d_inner_cv_gamma_on_m37e"
    assert ARM_RCSP == "m36d_cross_subject_rcsp_on_m37e"


def test_ties_stay_near_the_published_gamma():
    assert choose_gamma({0.0: 0.5, 0.01: 0.5, 0.05: 0.5, 0.15: 0.5}) == GAMMA
    assert choose_gamma({0.0: 0.8, 0.01: 0.5, 0.05: 0.5, 0.15: 0.8}) == 0.0
    assert choose_gamma({0.0: 0.2, 0.01: 0.2, 0.05: 0.4, 0.15: 0.4}) == GAMMA


def test_the_prior_mix_is_trace_normalized_before_the_ridge():
    a = np.eye(4)
    a[0, 1] = a[1, 0] = 0.2
    b = 2.0 * np.eye(4)
    mixed = mix_prior(a, b, beta=0.15, gamma=0.02)
    bare = 0.85 * trace_norm(a) + 0.15 * trace_norm(b)
    assert np.allclose(mixed, bare + 0.02 * np.eye(4))
    assert abs(np.trace(trace_norm(a)) - 1.0) < 1e-12
    assert np.allclose(mixed, mixed.T)
