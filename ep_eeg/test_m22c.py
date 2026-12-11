"""M22C structural checks. They do not load a session."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg.m21c import build_sources
from ep_eeg.m21e import certificate_now, symmetry_gap
from ep_eeg.m22c import (
    HIDDEN_BUDGET, READ_BUDGET, RHO_CAP, WTA_BUDGET, build_split, build_wta,
    free_row_mass, halves, paley_read_signs,
)
from ep_eeg import m20d as D


def test_no_e_loader():
    tree = ast.parse(Path(__file__).with_name("m22c.py").read_text())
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


def test_paley_columns_sum_to_zero():
    signs = paley_read_signs()
    assert signs.shape == (12, 4)
    assert np.allclose(signs.sum(0), 0.0)
    assert np.allclose(signs.T @ signs, 12 * np.eye(4))


def test_split_routes_each_row_to_one_half():
    g = build_split(21000)
    g["leak"] = np.ones(g["n"], float)
    first, second = halves(g)
    sense = g["path"] == D.PATHS["sense"]
    pre, post = g["pre"], g["post"]
    even = sense & (pre % 2 == 0)
    odd = sense & (pre % 2 == 1)
    assert set(post[even].tolist()) <= first
    assert set(post[odd].tolist()) <= second
    assert len(first) == 6 and len(second) == 6
    # Every kept magnitude matches the unsplit M21C edge.
    full = build_sources(21000, 64)
    full_w = {(int(a), int(b)): float(w) for a, b, w, p in zip(
        full["pre"], full["post"], full["lr"].brain.efficacy, full["path"]) if p == D.PATHS["sense"]}
    for a, b, w, p in zip(pre, post, g["lr"].brain.efficacy, g["path"]):
        if p == D.PATHS["sense"]:
            assert np.isclose(w, full_w[(int(a), int(b))])
    assert not np.any((pre < 64) & (post < 64))
    assert certificate_now(g).get("certified")
    assert symmetry_gap(g) == 0.0
    assert free_row_mass(g) <= RHO_CAP + 1e-8


def test_wta_readout_is_balanced_and_under_the_cap():
    g = build_wta(21000)
    g["leak"] = np.ones(g["n"], float)
    eff = np.asarray(g["lr"].brain.efficacy, float)
    pre, post = g["pre"], g["post"]
    big = {int(i): k for k, i in enumerate(g["big"].ravel())}
    out = {int(i): k for k, i in enumerate(g["out"])}
    read = np.zeros((12, 4))
    for a, b, w in zip(pre, post, eff):
        if int(a) in big and int(b) in out:
            read[big[int(a)], out[int(b)]] = w
    assert np.allclose(read.sum(0), 0.0, atol=1e-8)
    outlet = np.zeros((4, 4))
    for a, b, w in zip(pre, post, eff):
        if int(a) in out and int(b) in out:
            outlet[out[int(a)], out[int(b)]] = w
    off = outlet[~np.eye(4, dtype=bool)]
    assert np.all(off < 0.0)
    assert np.allclose(outlet, outlet.T)
    assert free_row_mass(g) <= RHO_CAP + 1e-8
    assert certificate_now(g).get("certified")
    assert symmetry_gap(g) == 0.0
    assert HIDDEN_BUDGET == 0.10 and READ_BUDGET == 0.50 and WTA_BUDGET == 0.30
