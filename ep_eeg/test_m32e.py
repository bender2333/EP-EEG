"""M32E harness. No session is loaded."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg.m31e import NEIGHBORS as N31
from ep_eeg.m32e import ARM_DUAL, ARM_EMA, LAM, LINE_EMA, NEIGHBORS, causal_adapt, prepare


def test_no_e_loader_and_the_neighbor_table_is_unchanged():
    path = Path(__file__).resolve().parent / "m32e.py"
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
    assert LAM == 0.05 and LINE_EMA == 0.7600


def test_causal_update_does_not_read_the_future():
    raw = np.zeros((3, 11, 2))
    raw[1] = 1.0
    raw[2] = 10.0
    train, val, stats = causal_adapt(raw, raw)
    train2, val2, _ = causal_adapt(raw, raw + 50.0)
    assert np.allclose(train, train2)
    assert not np.allclose(val, val2)
    width = raw.shape[-1]
    std = raw.reshape(-1, width).std(axis=0)
    std = np.where(std < 1e-12, 1.0, std)
    assert np.allclose(train[0], (raw[0] - stats["mean"]) / std)
    mu = (1.0 - LAM) * stats["mean"] + LAM * raw[0].mean(axis=0)
    assert np.allclose(train[1], (raw[1] - mu) / std)
    dual = prepare(1, 0, ARM_DUAL)
    ema = prepare(1, 0, ARM_EMA)
    assert dual["ns"] == 308 and ema["ns"] == 154
