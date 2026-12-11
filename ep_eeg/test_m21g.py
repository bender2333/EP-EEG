"""M21G structural checks. They do not load a session."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg.m21g_graphs import (
    ALPHA, OUT_FROM_PORT, RHO_CAP, build, outlet_matrix, outlet_signs, port_index, weight_mode_split,
)
from ep_eeg.m21g_run import _cache_previous


def test_no_e_loader():
    root = Path(__file__).resolve().parent
    bad = ("load_e_session", "load_subject_gate", "holdout", "EPEEG_GATE")
    for name in ("m21g_graphs.py", "m21g_run.py"):
        tree = ast.parse((root / name).read_text())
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
            assert token not in names and token not in constants, name


def test_hadamard_columns_are_balanced_and_orthogonal():
    S = outlet_signs()
    assert S.shape == (88, 4)
    assert np.allclose(S.sum(0), 0.0)
    assert np.allclose(S.T @ S, 88 * np.eye(4))
    assert set(np.unique(S)).issubset({-1.0, 1.0})


def test_ports_are_disjoint_balanced_and_orthogonal():
    cols = []
    for c in range(4):
        ids, signs = port_index(c)
        assert len(ids) == 8
        assert np.unique(ids).size == 8
        assert abs(signs.sum()) < 1e-12
        col = np.zeros(88)
        col[ids] = signs
        cols.append(col)
    Mtx = np.column_stack(cols)
    assert np.allclose(Mtx.T @ Mtx, 8 * np.eye(4))
    assert np.allclose(Mtx.sum(0), 0.0)


def test_cache_row_zero_reads_nothing():
    cache = np.arange(22, dtype=float).reshape(11, 2)  # one trial, two carry neurons, repeated conceptually
    # indices 0 and 11 would be trial starts if nsub is 11; here cache only has 11 rows
    h = _cache_previous(np.ones((11, 2)), [0, 1, 2])
    assert np.allclose(h[0], 0.0)
    assert np.allclose(h[1], 1.0)
    assert np.allclose(h[2], 1.0)


def test_graphs_stay_symmetric_under_the_cap():
    import cadence as cd
    for arch in ("big_small_diff_init", "big_small_sparse_diff", "big_small_sparse_diff_carry"):
        g = build(arch)
        cert = cd.certificate(g["lr"].brain, sources=range(g["ns"]))
        sym = cd.ep_structure(g["lr"].brain, fixed_inputs=range(g["ns"]))
        assert cert.certified
        assert cert.weighted_row_mass_free <= RHO_CAP + 1e-9
        assert sym.free_asymmetry <= 1e-12
        modes = weight_mode_split(outlet_matrix(g))
        assert modes["common_fraction"] <= 1e-12
        if arch != "big_small_diff_init":
            fan = (np.abs(outlet_matrix(g)) > 0).sum(0)
            assert np.all(fan == 8)
    assert build("big_small_sparse_diff_carry")["alpha"] == ALPHA
    assert OUT_FROM_PORT == 0.50
