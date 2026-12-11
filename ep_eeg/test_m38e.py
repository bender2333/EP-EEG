"""M38E harness. No BCI IV-2a E session is loaded."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg import m20d as D
from ep_eeg.m21c import build_sources
from ep_eeg.m35e import NEIGHBORS
from ep_eeg.m37e import halves, phasic_of
from ep_eeg.m38e import (
    ARM_PRE, ARM_SPLIT, CHANNELS, CLASS_NAMES, DECAY, LINE, N_SRC, RUN_LABEL,
    prepare, split_sensory,
)


def test_no_e_loader_split_and_physionet_map():
    path = Path(__file__).resolve().parent / "m38e.py"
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
    assert LINE == 0.7102623456790123 and DECAY == 1e-4 and N_SRC == 128
    assert len(CHANNELS) == 22 and len(NEIGHBORS) == 22
    assert CLASS_NAMES == ("left_hand", "right_hand", "feet", "hands")
    assert RUN_LABEL[4] == {"T1": 0, "T2": 1}
    assert RUN_LABEL[6] == {"T1": 3, "T2": 2}
    tonic = np.arange(12, dtype=float).reshape(2, 3, 2)
    phase = phasic_of(tonic)
    assert np.allclose(phase[:, 0], 0.0)
    g = prepare(1, 0, ARM_SPLIT)
    assert g["ns"] == 128 and g["lr"].config.decay == DECAY
    h = prepare(1, 0, ARM_PRE)
    assert h["ns"] == 128 and h["lr"].config.decay == DECAY
    base = build_sources(21001, 128)
    split = split_sensory(base)
    first, second = halves(base)
    sense = split["path"] == D.PATHS["sense"]
    seen = set()
    for pre, post, is_sense in zip(split["pre"], split["post"], sense):
        if not is_sense:
            continue
        seen.add(int(pre) % 2)
        allowed = first if int(pre) % 2 == 0 else second
        assert int(post) in allowed
    assert seen == {0, 1}
    assert ARM_SPLIT != ARM_PRE
