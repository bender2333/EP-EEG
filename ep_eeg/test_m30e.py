"""M30E harness. No session is loaded."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg.m20d import ETA, PATHS
from ep_eeg.m21e import certificate_now, symmetry_gap
from ep_eeg.m27e import build_bands
from ep_eeg.m30e import (
    ARM_8, ARM_COS, ARM_PRIV, BANDS8, LINE_BANK, LINE_PRIVATE, eta_at, prepare,
)


def test_no_e_loader():
    path = Path(__file__).resolve().parent / "m30e.py"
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


def test_schedule_and_lines():
    assert eta_at(0) == float(ETA)
    assert eta_at(499) == float(ETA)
    assert abs(eta_at(500) - float(ETA)) < 1e-12
    assert abs(eta_at(1500) - 0.1 * float(ETA)) < 1e-12
    assert LINE_PRIVATE == 0.7164
    assert LINE_BANK == 0.7350
    assert BANDS8[0] == (4.0, 8.0) and BANDS8[-1] == (32.0, 36.0) and len(BANDS8) == 8


def _read_targets(g):
    read = g["path"] == PATHS["read"]
    pre, post = g["pre"][read], g["post"][read]
    incoming = {}
    for a, b in zip(pre, post):
        if int(b) in set(int(x) for x in g["out"]):
            incoming.setdefault(int(b), set()).add(int(a))
    return incoming


def test_private_readout_keeps_free_weights_and_fan_in_three():
    priv = prepare(1, 0, ARM_PRIV)
    full = build_bands(21100, 4)
    assert priv["ns"] == 88 and priv["big"].shape == (3, 4)
    eff_p = np.asarray(priv["lr"].brain.efficacy, float)
    eff_f = np.asarray(full["lr"].brain.efficacy, float)
    free_p = {(int(a), int(b)): float(w) for a, b, w, path in zip(priv["pre"], priv["post"], eff_p, priv["path"])
              if int(path) != PATHS["read"] and int(path) != PATHS["sense"]}
    free_f = {(int(a), int(b)): float(w) for a, b, w, path in zip(full["pre"], full["post"], eff_f, full["path"])
              if int(path) != PATHS["read"] and int(path) != PATHS["sense"]}
    assert free_p == free_f
    incoming = _read_targets(priv)
    assert len(incoming) == 4
    for c, outlet in enumerate(priv["out"]):
        expect = {int(priv["big"][li, c]) for li in range(3)}
        assert incoming[int(outlet)] == expect
    priv["leak"] = np.ones(priv["n"])
    assert symmetry_gap(priv) == 0.0
    assert certificate_now(priv).get("certified")
    wide = prepare(1, 0, ARM_8)
    assert wide["ns"] == 176
    cos = prepare(1, 0, ARM_COS)
    assert cos["ns"] == 154 and cos["lr"].config.eta == float(ETA)
