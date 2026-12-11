"""M33E harness. No session is loaded."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg import m27e as P
from ep_eeg.m31e import NEIGHBORS as N31
from ep_eeg.m33e import (
    ARM_EMA, ARM_TRI, LAM, LINE, N_CSP, N_DUAL, NEIGHBORS, build_triscale, fit_ovr, prepare,
)


def test_no_e_loader_and_the_neighbor_table_is_unchanged():
    path = Path(__file__).resolve().parent / "m33e.py"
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
    assert LAM == 0.05 and LINE == 0.7917


def test_triscale_keeps_the_dual_synapses_and_adds_csp_fans():
    init = 21000
    base = P.build_bands(init, 14)
    tri = build_triscale(init)
    assert tri["ns"] == N_DUAL + N_CSP == 336
    assert prepare(1, 0, ARM_EMA)["ns"] == 308
    assert prepare(1, 0, ARM_TRI)["ns"] == 336

    def pairs(g, shift_from):
        out = {}
        for i, (pre, post) in enumerate(zip(g["pre"], g["post"])):
            pre, post = int(pre), int(post)
            if pre >= shift_from:
                pre += N_CSP
            if post >= shift_from:
                post += N_CSP
            out[(pre, post)] = (float(np.asarray(g["lr"].brain.efficacy, float)[i]), int(g["path"][i]))
        return out

    base_pairs = pairs(base, N_DUAL)
    tri_eff = np.asarray(tri["lr"].brain.efficacy, float)
    tri_pairs = {(int(a), int(b)): (float(w), int(p))
                 for a, b, w, p in zip(tri["pre"], tri["post"], tri_eff, tri["path"])}
    for key, val in base_pairs.items():
        assert tri_pairs[key] == val
    posts = set(tri["small"].ravel().tolist())
    for s in range(N_DUAL, N_DUAL + N_CSP):
        hits = [post for pre, post in tri_pairs if pre == s]
        assert set(hits) == posts and len(hits) == len(posts)
    incoming = [pre for pre, post in tri_pairs if post < tri["ns"] and pre >= N_DUAL]
    assert incoming == []


def test_csp_filters_ignore_the_held_out_trials():
    rng = np.random.default_rng(0)
    seg = rng.normal(size=(40, 22, 750))
    y = np.tile(np.arange(4), 10)
    first = fit_ovr(seg[:32], y[:32])
    poisoned = seg.copy()
    poisoned[32:] += 1000.0
    second = fit_ovr(poisoned[:32], y[:32])
    assert first.shape == (7, 4, 22)
    assert np.allclose(first, second)
