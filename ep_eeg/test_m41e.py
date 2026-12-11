"""M41E harness. The training module does not load an E session."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg import m20c as C20
from ep_eeg import m20d as D
from ep_eeg import m21e as E
from ep_eeg.m36e import free_row_mass
from ep_eeg.m37e import halves
from ep_eeg.m41e import (
    ARM_OVO, ARM_PRE, DECAY, LINE, N_SRC, PAIRS, READ_DECAY, READ_EXTRA, SECONDARY,
    decay_readout, fit_ovo, prepare,
)


def test_no_e_loader_ovo_pairs_and_certified_graph():
    path = Path(__file__).resolve().parent / "m41e.py"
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
    assert PAIRS == ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
    assert READ_DECAY == 1e-3 and abs(READ_EXTRA - (1.0 - 1e-3) / (1.0 - 1e-4)) < 1e-15
    g = prepare(1, 0)
    assert g["ns"] == N_SRC and g["lr"].config.decay == DECAY
    assert E.certificate_now(g).get("certified") is True
    assert E.symmetry_gap(g) == 0.0
    assert free_row_mass(g) <= 0.80 + 1e-8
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
    assert E.symmetry_gap(g) == 0.0
    assert E.certificate_now(g).get("certified") is True
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(4), 8)
    seg = rng.normal(size=(len(y), 22, 750))
    filters = fit_ovo(seg, y, C20.BANDS8[:1], reg=0.05)
    assert filters.shape == (1, 12, 22)
    assert ARM_OVO != ARM_PRE
