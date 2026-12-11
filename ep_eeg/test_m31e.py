"""M31E harness. No session is loaded."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg.m22e import ALPHA_HALF
from ep_eeg.m31e import ARM_DUAL, ARM_LAP, LINE, NEIGHBORS, features_of, laplacian, prepare


def test_no_e_loader():
    path = Path(__file__).resolve().parent / "m31e.py"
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


def test_neighbor_graph_is_symmetric_and_laplacian_removes_a_constant():
    assert len(NEIGHBORS) == 22
    assert LINE == 0.7350
    edges = set()
    for i, nbrs in enumerate(NEIGHBORS):
        assert len(nbrs) == len(set(nbrs)) and i not in nbrs
        for j in nbrs:
            edges.add((i, j))
    for i, j in edges:
        assert (j, i) in edges
    seg = np.ones((2, 22, 8))
    seg[:, :, :] = np.arange(22)[None, :, None]
    lap = laplacian(seg)
    # a constant field has Laplacian zero
    assert np.allclose(laplacian(np.ones((1, 22, 4))), 0.0)
    assert lap.shape == seg.shape
    g = prepare(1, 0, ARM_LAP)
    dual = prepare(1, 0, ARM_DUAL)
    assert g["ns"] == 154 and dual["ns"] == 308
    assert g["alpha"] == ALPHA_HALF and dual["alpha"] == ALPHA_HALF
    raw = np.random.default_rng(0).normal(size=(2, 22, 750))
    bands = ((4.0, 8.0), (8.0, 12.0), (12.0, 16.0), (16.0, 20.0), (20.0, 24.0), (24.0, 28.0), (28.0, 32.0))
    assert features_of(raw, ARM_LAP).shape == (2, 11, 154)
    both = features_of(raw, ARM_DUAL)
    assert both.shape == (2, 11, 308)
    assert np.allclose(both[:, :, 154:], features_of(raw, ARM_LAP))
    del bands
