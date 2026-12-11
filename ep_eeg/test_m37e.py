"""M37E harness. No session is loaded."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg import m20d as D
from ep_eeg.m21c import build_sources
from ep_eeg.m37e import (
    ARM_PH, ARM_SPLIT, DECAY, LINE, halves, phasic_of, prepare, split_sensory,
)


def test_no_e_loader_decay_and_phasic_contrast():
    path = Path(__file__).resolve().parent / "m37e.py"
    tree = ast.parse(path.read_text())
    names = set()
    constants = set()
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
    assert DECAY == 1e-4 and LINE == 0.7000
    tonic = np.arange(12, dtype=float).reshape(2, 3, 2)
    phase = phasic_of(tonic)
    assert np.allclose(phase[:, 0], 0.0)
    assert np.allclose(phase[:, 1:], tonic[:, 1:] - tonic[:, :-1])
    g = prepare(1, 0, ARM_SPLIT)
    assert g["ns"] == 64 and g["lr"].config.decay == DECAY
    h = prepare(1, 0, ARM_PH)
    assert h["ns"] == 128 and h["lr"].config.decay == DECAY
    base = build_sources(21000, 64)
    split = split_sensory(base)
    first, second = halves(base)
    sense = split["path"] == D.PATHS["sense"]
    for pre, post, is_sense in zip(split["pre"], split["post"], sense):
        if not is_sense:
            continue
        allowed = first if int(pre) % 2 == 0 else second
        assert int(post) in allowed
    assert ARM_PH != ARM_SPLIT
