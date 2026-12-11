"""M40E harness. No BCI IV-2a E session is loaded."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg import m20d as D
from ep_eeg import m21e as E
from ep_eeg.m37e import halves
from ep_eeg.m40e import (
    ARM_AVG, ARM_PRE, DECAY, LINE, READ_DECAY, READ_EXTRA, SECONDARY, SUBJECTS,
    WINDOW, TailMean, decay_readout, prepare,
)


def test_no_e_loader_evenodd_polyak_and_readout_decay():
    path = Path(__file__).resolve().parent / "m40e.py"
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
    assert LINE == 0.7102623456790123 and SECONDARY == 0.720
    assert READ_DECAY == 1e-3 and DECAY == 1e-4
    assert abs(READ_EXTRA - (1.0 - 1e-3) / (1.0 - 1e-4)) < 1e-15
    assert WINDOW[ARM_AVG] == (750, 1500) and WINDOW[ARM_PRE] == (500, 1000)
    assert SUBJECTS == tuple(range(1, 61)) and 88 not in SUBJECTS
    g = prepare(1, 0)
    assert g["ns"] == 128 and g["lr"].config.decay == DECAY
    first, second = halves(g)
    sense = g["path"] == D.PATHS["sense"]
    seen = set()
    for pre, post, is_sense in zip(g["pre"], g["post"], sense):
        if not is_sense:
            continue
        seen.add(int(pre) % 2)
        allowed = first if int(pre) % 2 == 0 else second
        assert int(post) in allowed
    assert seen == {0, 1}
    before = np.asarray(g["lr"].brain.efficacy, float).copy()
    read = g["path"] == D.PATHS["read"]
    decay_readout(g)
    after = np.asarray(g["lr"].brain.efficacy, float)
    assert np.allclose(after[read], before[read] * READ_EXTRA)
    assert np.allclose(after[~read], before[~read])
    assert E.symmetry_gap(g) == 0.0
    assert E.certificate_now(g).get("certified") is True
    eff, bias = after, np.asarray(g["lr"].brain.bias, float)
    tail = TailMean(750, 1500)
    for step in range(750, 1501):
        tail.add(step, eff, bias)
    avg, _ = tail.mean()
    assert tail.n == 751
    assert np.allclose(avg, eff)
    g["lr"].brain = g["lr"].brain.with_parameters(efficacy=avg, bias=bias)
    assert E.symmetry_gap(g) == 0.0
    assert E.certificate_now(g).get("certified") is True
    assert ARM_AVG != ARM_PRE
