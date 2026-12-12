"""M23C structural checks. They do not load a session."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg.m21e import certificate_now, symmetry_gap
from ep_eeg.m23c import (
    BANDS8, N_SRC, build_split, halves, repeat_subwindows, sign_flip, trial_logpower_band,
)
from ep_eeg.m35e import GAMMA, NEIGHBORS
from ep_eeg import m20d as D


def test_no_e_loader():
    tree = ast.parse(Path(__file__).with_name("m23c.py").read_text())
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


def test_eight_bands_and_the_m35e_shrinkage():
    assert len(BANDS8) == 8
    assert BANDS8[0] == (4.0, 8.0) and BANDS8[-1] == (32.0, 36.0)
    assert N_SRC == 64
    assert GAMMA == 0.05
    assert len(NEIGHBORS) == 22


def test_whole_trial_power_is_one_number_per_trial():
    x = np.zeros((2, 3, 4))
    x[0, 0] = np.array([1.0, -1.0, 1.0, -1.0])
    x[1, 0] = np.array([2.0, 0.0, 0.0, 0.0])
    rows = np.array([[1.0, 0.0, 0.0]])
    feat = trial_logpower_band(x, rows)
    assert feat.shape == (2, 1)
    assert np.isclose(feat[0, 0], np.log(1e-12 + 1.0))
    assert np.isclose(feat[1, 0], np.log(1e-12 + 1.0))
    tiled = repeat_subwindows(feat, 11)
    assert tiled.shape == (2, 11, 1)
    assert np.allclose(tiled[0], tiled[0, :1])
    assert np.allclose(tiled[:, 0, :], feat)


def test_sign_flip_of_a_unanimous_difference():
    out = sign_flip(np.ones(9))
    assert out["win"] == 9 and out["loss"] == 0
    assert out["count"] == 2
    assert abs(out["p"] - 2 / 512) < 1e-15
    zero = sign_flip(np.zeros(9))
    assert zero["p"] == 1.0 and zero["tie"] == 9


def test_split_routes_and_certifies():
    g = build_split(21000)
    g["leak"] = np.ones(g["n"], float)
    first, second = halves(g)
    sense = g["path"] == D.PATHS["sense"]
    pre, post = g["pre"], g["post"]
    assert set(post[sense & (pre % 2 == 0)].tolist()) <= first
    assert set(post[sense & (pre % 2 == 1)].tolist()) <= second
    assert not np.any((pre < 64) & (post < 64))
    assert certificate_now(g).get("certified")
    assert symmetry_gap(g) == 0.0
