"""M38D harness. Does not load a session."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg.m38d import (
    ARM_PHASE, ARM_RIEMANN, LINE, PHASE_OF_SUB, PHASE_SLICES, matrix_exp, matrix_log,
    top_fisher, _tangent,
)


def test_no_e_loader_on_the_tval_packer():
    tree = ast.parse((Path(__file__).resolve().parent / "m38d.py").read_text())
    pack = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "pack")
    names = {getattr(n, "id", None) or getattr(n, "attr", None) for n in ast.walk(pack)}
    assert "load_e_session" not in names
    assert ARM_RIEMANN == "m38d_riemann_tangent_on_m38e"
    assert ARM_PHASE == "m38d_three_phase_erd_on_m38e"
    assert abs(LINE - 0.7141203703703703) < 1e-15
    assert PHASE_SLICES == ((0, 313), (188, 563), (438, 750))
    assert PHASE_OF_SUB == (0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2)
    assert all(0 <= a < c <= 750 for a, c in PHASE_SLICES)


def test_equal_scores_keep_the_earlier_coordinates():
    x = np.ones((8, 10))
    y = np.tile(np.arange(4), 2)
    keep, _ = top_fisher(x, y, 8)
    assert list(keep) == list(range(8))


def test_tangent_at_the_log_euclidean_mean_is_zero():
    spd = np.stack([np.diag([1.0, 2, 3, 4, 2, 2, 2, 2]), np.diag([4.0, 2, 3, 1, 2, 2, 2, 2])])
    mean_log = matrix_log(spd).mean(axis=0)
    got = _tangent(spd, mean_log)
    # each matrix's tangent is not zero, but the mean matrix's tangent is
    mean = matrix_exp(mean_log)
    zero = _tangent(mean[None], mean_log)
    assert np.allclose(zero, 0.0, atol=1e-8)
    assert got.shape == (2, 8, 8)
