"""M34E harness. No session is loaded."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg import m20d as D
from ep_eeg import m21e as E
from ep_eeg.m31e import NEIGHBORS as N31
from ep_eeg.m34e import (
    BRIDGE_MASS, LINE, N_CSP, N_DUAL, NEIGHBORS, RANGES, ROW_LIMIT, SENSE_MASS,
    build_balanced, row_mass,
)


def test_no_e_loader_and_the_neighbor_table_is_unchanged():
    path = Path(__file__).resolve().parent / "m34e.py"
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
    assert NEIGHBORS == N31
    assert LINE == 0.7813 and SENSE_MASS == 0.10


def test_each_scale_owns_one_third_of_the_row_mass():
    g = build_balanced(21000)
    assert g["ns"] == 336
    assert abs(g["scale_weights"][2] / g["scale_weights"][0] - (154 / 28)) < 1e-12
    sense = g["path"] == D.PATHS["sense"]
    bridge = g["path"] == D.PATHS["bridge"]
    sm = row_mass(g, sense)
    bm = row_mass(g, bridge)
    assert np.allclose(sm[g["small"].ravel()], SENSE_MASS)
    assert np.allclose(bm[g["big"].ravel()], BRIDGE_MASS)
    assert float(row_mass(g).max()) <= ROW_LIMIT + 1e-8
    g["leak"] = np.ones(g["n"], float)
    assert E.symmetry_gap(g) == 0.0
    assert E.certificate_now(g).get("certified")
    pools = [set(int(v) for v in nodes) for nodes in g["small"]]
    bigs = [set(int(v) for v in nodes) for nodes in g["big"]]
    home = {}
    for qi, (nodes, bnodes) in enumerate(zip(pools, bigs)):
        for n in nodes | bnodes:
            home[n] = qi
    for pre, post, is_sense in zip(g["pre"], g["post"], sense):
        if not is_sense:
            continue
        qi = next(i for i, (a, b) in enumerate(RANGES) if a <= int(pre) < b)
        assert int(post) in pools[qi]
    for pre, post, is_bridge in zip(g["pre"], g["post"], bridge):
        if not is_bridge:
            continue
        assert home[int(pre)] == home[int(post)]
    assert N_CSP == 28 and N_DUAL == 308
