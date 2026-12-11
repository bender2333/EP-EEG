"""M25C structural checks. They do not load a session."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg.m25c import apply_ea, cumulative_log, reference_whiten


def test_no_e_loader():
    tree = ast.parse(Path(__file__).with_name("m25c.py").read_text())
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


def test_ea_maps_the_training_covariance_near_identity():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(22, 22))
    cov = A @ A.T
    # Two identical trials so the mean covariance is exactly this shape's second moment.
    base = np.linalg.cholesky(cov + np.eye(22))
    noise = rng.normal(size=(8, 22, 40))
    seg = np.einsum("ij,njt->nit", base, noise)
    W = reference_whiten(seg)
    aligned = apply_ea(seg, W)
    got = np.einsum("nit,njt->ij", aligned, aligned) / aligned.shape[-1] / aligned.shape[0]
    assert np.allclose(got, np.eye(22), atol=1e-5)


def test_cumulative_does_not_see_later_subwindows():
    power = np.zeros((1, 4, 1))
    power[0, :, 0] = [1.0, 3.0, 100.0, 100.0]
    c = cumulative_log(power)
    assert np.isclose(c[0, 0, 0], np.log(1e-12 + 1.0))
    assert np.isclose(c[0, 1, 0], np.log(1e-12 + 2.0))
    changed = power.copy()
    changed[0, 2:, 0] = 0.0
    c2 = cumulative_log(changed)
    assert np.allclose(c2[0, :2], c[0, :2])
    assert not np.isclose(c2[0, 2, 0], c[0, 2, 0])
