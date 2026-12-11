"""M33D harness. Does not load a session."""
import ast
from pathlib import Path

from ep_eeg.m21c import prepare
from ep_eeg.m33d import ARM_DECAY, ARM_GAIN, DECAY, V_RMS


def test_no_e_loader():
    tree = ast.parse((Path(__file__).resolve().parent / "m33d.py").read_text())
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


def test_m21c_is_already_centered_so_arm1_is_decay():
    g = prepare(1, 0)
    assert g["lr"].config.centered is True
    assert g["lr"].config.decay == 0.0
    assert DECAY == 1e-4
    assert V_RMS == 3.0
    assert ARM_DECAY == "m33d_centered_symmetric_ep_on_m21c"
    assert ARM_GAIN == "m33d_nonlinear_cortical_gain3x_on_m21c"
