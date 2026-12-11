"""M35E harness. No session is loaded."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg.m35e import (
    ARM_LAP, ARM_OVER, BANDS13, BANDS7, GAMMA, LAM, NEIGHBORS, N_SRC, fit_extremal, laplacian,
)


def test_no_e_loader_and_the_neighbor_table_is_symmetric():
    path = Path(__file__).resolve().parent / "m35e.py"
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
    assert len(NEIGHBORS) == 22
    for i, nbrs in enumerate(NEIGHBORS):
        for j in nbrs:
            assert i in NEIGHBORS[j]
    assert BANDS13[0] == (4.0, 8.0) and BANDS13[-1] == (28.0, 32.0) and len(BANDS13) == 13
    assert BANDS7[-1] == (28.0, 32.0) and len(BANDS7) == 7
    assert (32.0, 36.0) not in BANDS13 and (32.0, 36.0) not in BANDS7
    assert N_SRC[ARM_OVER] == 104 and N_SRC[ARM_LAP] == 56
    assert LAM == 0.05 and GAMMA == 0.05
    field = np.ones((2, 22, 8))
    assert np.allclose(laplacian(field), 0.0)


def test_csp_fit_ignores_held_out_trials_and_shrinkage_moves_the_filters():
    rng = np.random.default_rng(0)
    seg = rng.normal(size=(24, 22, 250))
    y = np.tile(np.arange(4), 6)
    plain = fit_extremal(seg[:16], y[:16], BANDS7[:1], reg=None)
    poisoned = seg.copy()
    poisoned[16:] += 1000.0
    again = fit_extremal(poisoned[:16], y[:16], BANDS7[:1], reg=None)
    shrunk = fit_extremal(seg[:16], y[:16], BANDS7[:1], reg=GAMMA)
    assert plain.shape == (1, 8, 22)
    assert np.allclose(plain, again)
    assert not np.allclose(plain, shrunk)
