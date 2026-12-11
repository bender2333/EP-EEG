"""M22E harness. No session is loaded."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg.m22e import ALPHA_HALF, ALPHA_SLOW, alpha_of, prepare, refresh_cache


def test_no_e_loader():
    path = Path(__file__).resolve().parent / "m22e.py"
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


def test_alphas_and_masks():
    assert abs(ALPHA_HALF - np.exp(-0.5)) < 1e-15
    assert abs(ALPHA_SLOW - np.exp(-0.25)) < 1e-15
    assert alpha_of("bsl_carry_fresh_half") == ALPHA_HALF
    assert alpha_of("bsl_carry_fresh_slow") == ALPHA_SLOW
    assert alpha_of("bsl_carry_fresh_soft_big") == ALPHA_HALF
    g = prepare(1, 0, "bsl_carry_fresh_soft_big")
    assert np.all(g["leak"][g["big"].ravel()] == 0.5)
    assert np.all(g["leak"][g["small"].ravel()] == 1.0)
    assert np.all(prepare(1, 0, "bsl_carry_fresh_half")["leak"] == 1.0)


def test_refresh_does_not_change_weights():
    g = prepare(1, 0, "bsl_carry_fresh_half")
    before = np.asarray(g["lr"].brain.efficacy, float).copy()
    bias = np.asarray(g["lr"].brain.bias, float).copy()
    X = np.zeros((2 * 11, g["ns"]))
    cache = refresh_cache(g, X)
    assert cache is not None and cache.shape == (22, len(g["big"].ravel()))
    assert np.allclose(g["lr"].brain.efficacy, before)
    assert np.allclose(g["lr"].brain.bias, bias)
    assert np.all(cache[0] == 0.0)
    assert np.all(cache[11] == 0.0)
