"""M26C structural checks. They do not load a session."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg.m21e import certificate_now, symmetry_gap
from ep_eeg.m26c import READ_SCALE, build_super, pretrain_counts
from ep_eeg.m36e import free_row_mass
from ep_eeg import m20d as D


def test_no_e_loader():
    tree = ast.parse(Path(__file__).with_name("m26c.py").read_text())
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


def test_pretrain_budget_sums_to_1500():
    counts = pretrain_counts()
    assert counts == [188, 188, 188, 188, 187, 187, 187, 187]
    assert sum(counts) == 1500


def test_three_columns_share_the_outlet_and_certify():
    g = build_super(1, 0)
    assert g["n"] == 204 and g["ns"] == 128
    assert certificate_now(g).get("certified")
    assert symmetry_gap(g) == 0.0
    assert free_row_mass(g) <= 0.80 + 1e-8
    assert READ_SCALE == 1.0 / 3.0
    pre, post, path = g["pre"], g["post"], g["path"]
    assert not np.any((pre < 128) & (post < 128))
    # Columns do not touch each other's lakes. 128..199 are the three columns.
    lake = (pre >= 128) & (pre < 200) & (post >= 128) & (post < 200)
    same = (pre[lake] - 128) // 24 == (post[lake] - 128) // 24
    assert np.all(same)
    wta = path == 6
    assert np.all((pre[wta] >= 200) & (post[wta] >= 200))
