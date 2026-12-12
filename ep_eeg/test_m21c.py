"""M21C structural checks. They do not load a session."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg.m21c import LAMBDA, N_SRC, PROMOTE_AT, SCREEN_BASE, build_sources, causal_adapt
from ep_eeg.m21e import certificate_now, symmetry_gap


def test_no_e_loader():
    path = Path(__file__).resolve().parent / "m21c.py"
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


def test_line_and_width():
    assert N_SRC == 64
    assert LAMBDA == 0.05
    assert abs(PROMOTE_AT - (SCREEN_BASE + 0.01)) < 1e-15
    assert abs(PROMOTE_AT - 0.7426388888888888) < 1e-15


def test_graph_is_certified_and_symmetric():
    g = build_sources(21000, N_SRC)
    g["leak"] = np.ones(g["n"], float)
    assert g["ns"] == 64
    assert certificate_now(g).get("certified")
    assert symmetry_gap(g) == 0.0
    pre, post = g["pre"], g["post"]
    assert not np.any((pre < 64) & (post < 64))


def test_causal_baseline_does_not_see_the_future():
    train = np.array([[[0.0], [2.0]], [[4.0], [6.0]]], float)
    val = np.array([[[100.0], [100.0]]], float)
    ztr, zva, info = causal_adapt(train, val, 0.05)
    rows = train.reshape(-1, 1)
    mu0 = float(rows.mean())
    std = float(rows.std())
    assert np.allclose(ztr[0], (train[0] - mu0) / std)
    mu1 = 0.95 * mu0 + 0.05 * float(train[0].mean())
    assert np.allclose(ztr[1], (train[1] - mu1) / std)
    mu2 = 0.95 * mu1 + 0.05 * float(train[1].mean())
    assert np.allclose(info["mu_after_train"], [mu2])
    assert np.allclose(zva[0], (val[0] - mu2) / std)
    # A different validation trial does not change any training row or the mu that enters validation.
    z2, zva2, info2 = causal_adapt(train, np.array([[[0.0], [0.0]]], float), 0.05)
    assert np.allclose(z2, ztr)
    assert np.allclose(info2["mu_after_train"], info["mu_after_train"])
    assert not np.allclose(zva2, zva)
