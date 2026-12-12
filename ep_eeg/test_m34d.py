"""M34D harness. Does not load a session."""
import ast
from pathlib import Path

from ep_eeg import m20d as D
from ep_eeg.m21e import symmetry_gap
from ep_eeg.m34d import ARM_BRIDGE, ARM_DECAY, BRIDGE_GAIN, DECAY, FREE_CEIL, scale_bridge
from ep_eeg.m35e import ARM_LAP, prepare


def test_no_e_loader():
    tree = ast.parse((Path(__file__).resolve().parent / "m34d.py").read_text())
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


def test_bridge_scale_is_symmetric_and_the_constants_are_fixed():
    assert DECAY == 1e-4
    assert BRIDGE_GAIN == 1.55
    assert FREE_CEIL == 0.95
    assert ARM_DECAY == "m34d_decay_1e4_on_m35e"
    assert ARM_BRIDGE == "m34d_big_lake_bridge_gain_plus_decay_on_m35e"
    g = prepare(1, 0, ARM_LAP)
    before = D.incoming(g, g["path"] == D.PATHS["bridge"]).copy()
    assert g["lr"].config.centered is True
    assert g["lr"].config.decay == 0.0
    scale_bridge(g, BRIDGE_GAIN)
    after = D.incoming(g, g["path"] == D.PATHS["bridge"])
    assert symmetry_gap(g) == 0.0
    assert abs(after[g["big"].ravel()].max() - 0.40 * BRIDGE_GAIN) < 1e-9
    assert abs(after[g["small"].ravel()].max() - before[g["small"].ravel()].max() * BRIDGE_GAIN) < 1e-9
    other = g["path"] != D.PATHS["bridge"]
    # non-bridge incoming mass is unchanged
    assert abs(D.incoming(g, other)[g["big"].ravel()].max() - 0.33) < 1e-9
