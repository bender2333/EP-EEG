"""M39D harness. Does not load a session."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg.m39d import ARM_FINE, ARM_TANGENT, LINE, SUB21, fisher_order
from eval.preprocess import SUB_STARTS, WIN_LEN


def test_grid_and_no_e_loader_in_pack():
    tree = ast.parse((Path(__file__).resolve().parent / "m39d.py").read_text())
    pack = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "pack")
    names = {getattr(n, "id", None) or getattr(n, "attr", None) for n in ast.walk(pack)}
    assert "load_e_session" not in names
    assert ARM_TANGENT == "m39d_subwindow_tangent_on_m38e"
    assert ARM_FINE == "m39d_half_stride_21_on_m38e"
    assert abs(LINE - 0.7141203703703703) < 1e-15
    assert SUB21 == tuple(int(round(k * 0.125 * 250)) for k in range(21))
    assert SUB21[-1] + WIN_LEN == 750 and len(SUB21) == 21
    assert set(SUB_STARTS).issubset(SUB21)


def test_fisher_ties_keep_the_earlier_index():
    x = np.ones((8, 10))
    y = np.tile(np.arange(4), 2)
    keep, _ = fisher_order(x, y, 4)
    assert list(keep) == [0, 1, 2, 3]
