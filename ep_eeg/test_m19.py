"""M19 harness. These checks do not load a session."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg.m19_run import z_outlet_predict


def test_no_e_loader():
    path = Path(__file__).resolve().parent / "m19_run.py"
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


def test_z_outlet_can_change_the_argmax():
    train = np.array([[0.0, 2.0, 0.0, 0.0], [0.0, 2.0, 0.1, 0.0]])
    test = np.array([[0.0, 2.0, 0.5, 0.0]])
    assert int(test.argmax(1)[0]) == 1
    assert int(z_outlet_predict(train, test)[0]) == 2
