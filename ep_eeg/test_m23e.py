"""M23E harness. No session is loaded."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg.m20d import build
from ep_eeg.m23e import ALPHA_BIG, ALPHA_SMALL, PROMOTE_AT, HALF_SCREEN, build_spatial, prepare


def test_no_e_loader():
    path = Path(__file__).resolve().parent / "m23e.py"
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


def test_alphas_and_line():
    assert abs(ALPHA_BIG - np.exp(-0.5)) < 1e-15
    assert abs(ALPHA_SMALL - np.exp(-1.0)) < 1e-15
    assert abs((HALF_SCREEN + 0.025) - PROMOTE_AT) < 1e-15
    g = prepare(1, 0, "bsl_carry_dual_timescale")
    assert g["alpha_small"] == ALPHA_SMALL
    assert np.all(g["leak"] == 1.0)
    assert prepare(1, 0, "bsl_carry_fresh_half_u1500")["U_target"] == 1500


def _edge_map(g, skip_read=False):
    eff = np.asarray(g["lr"].brain.efficacy, float)
    out = {}
    for i, (a, b) in enumerate(zip(g["pre"], g["post"])):
        if skip_read and int(g["path"][i]) == 4:
            continue
        out[(int(a), int(b))] = eff[i]
    return out


def test_full_readout_matches_spatial_hier_and_private_fan_in():
    full = build("spatial_hier", 21100)
    again = build_spatial(21100, private=False)
    assert _edge_map(full) == _edge_map(again) or np.allclose(
        [ _edge_map(full)[k] for k in _edge_map(full)],
        [ _edge_map(again)[k] for k in _edge_map(full)])
    left, right = _edge_map(full), _edge_map(again)
    assert left.keys() == right.keys()
    assert np.allclose([left[k] for k in left], [right[k] for k in left])
    priv = build_spatial(21100, private=True)
    shared = _edge_map(full, skip_read=True)
    other = _edge_map(priv, skip_read=True)
    assert shared.keys() == other.keys()
    assert np.allclose([shared[k] for k in shared], [other[k] for k in shared])
    read = priv["path"] == 4
    pre, post = priv["pre"][read], priv["post"][read]
    # 12 reciprocal pairs, 24 directed edges
    assert int(read.sum()) == 24
    out = set(int(i) for i in priv["out"])
    big = priv["big"]
    incoming = {int(o): set() for o in out}
    for a, b in zip(pre, post):
        if int(b) in out:
            incoming[int(b)].add(int(a))
    for c, outlet in enumerate(priv["out"]):
        expect = {int(big[li, c]) for li in range(3)}
        assert incoming[int(outlet)] == expect
    from ep_eeg.m21e import certificate_now
    priv["leak"] = np.ones(priv["n"])
    assert certificate_now(priv).get("certified")
