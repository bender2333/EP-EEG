"""M39E harness. No BCI IV-2a E session is loaded."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg import m20d as D
from ep_eeg.m37e import halves
from ep_eeg.m39e import (
    ARM_PRE, ARM_SPLIT, DECAY, LINE, N_SRC, N_TONIC, PRIMARY, SECONDARY, SUBJECTS,
    WTA_PATH, prepare, restore_outlet_and_sensory, _parameters,
)


def test_no_e_loader_tonic_split_and_fresh_outlet():
    path = Path(__file__).resolve().parent / "m39e.py"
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
    assert LINE == 0.7102623456790123 and SECONDARY == 0.720 and DECAY == 1e-4
    assert PRIMARY[ARM_SPLIT] == 1500 and PRIMARY[ARM_PRE] == 1000
    assert SUBJECTS == tuple(s for s in range(1, 61) if s != 88)
    assert 88 not in SUBJECTS and len(SUBJECTS) == 60
    g = prepare(1, 0, ARM_SPLIT)
    assert g["ns"] == N_SRC and g["lr"].config.decay == DECAY
    h = prepare(2, 1, ARM_PRE)
    assert h["ns"] == N_SRC and h["lr"].config.decay == DECAY
    first, second = halves(g)
    sense = g["path"] == D.PATHS["sense"]
    seen = set()
    for pre, post, is_sense in zip(g["pre"], g["post"], sense):
        if not is_sense:
            continue
        src = int(pre)
        seen.add(src < N_TONIC)
        allowed = first if src < N_TONIC else second
        assert int(post) in allowed
    assert seen == {True, False}
    eff0, bias0 = _parameters(g)
    eff = eff0.copy()
    bias = bias0.copy()
    read = g["path"] == D.PATHS["read"]
    cortical = g["path"] == D.PATHS["local_b"]
    eff[read] = 0.123
    eff[cortical] = eff[cortical] + 0.01
    bias[np.asarray(g["out"], int)] = 0.4
    g["lr"].brain = g["lr"].brain.with_parameters(efficacy=eff, bias=bias)
    restore_outlet_and_sensory(g, eff0, bias0)
    eff1, bias1 = _parameters(g)
    assert np.allclose(eff1[read], eff0[read])
    assert np.allclose(eff1[g["path"] == WTA_PATH], eff0[g["path"] == WTA_PATH])
    assert np.allclose(eff1[cortical], eff[cortical])
    assert np.allclose(bias1[np.asarray(g["out"], int)], bias0[np.asarray(g["out"], int)])
    assert ARM_SPLIT != ARM_PRE
