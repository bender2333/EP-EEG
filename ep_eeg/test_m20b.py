"""M20B harness. These checks do not load a session."""
import ast
from pathlib import Path

from ep_eeg.m20b import CROSS_LINE, NINE_LINE, SCREEN_LINE, TARGETS, admitted, screen_decision


def test_no_e_loader():
    path = Path(__file__).resolve().parent / "m20b.py"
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


def test_targets_and_lines():
    assert TARGETS == {"front_3e4": 3e-4, "front_1e3": 1e-3}
    assert abs(SCREEN_LINE - (0.6527777777777777 - 0.02)) < 1e-12
    assert abs(NINE_LINE - (0.4942129629629629 - 0.02)) < 1e-12
    assert abs(CROSS_LINE - (0.6527777777777777 + 0.03)) < 1e-12


def test_admission_needs_three_classes_and_a_positive_margin():
    assert admitted([0, 1, 2, 0], 1e-4)[0]
    assert not admitted([0, 0, 0, 1], 1e-4)[0]
    assert not admitted([0, 1, 2, 3], -1e-6)[0]
    assert not admitted([0, 1, 2, 3], None)[0]


def test_screen_promotes_the_larger_csp_gain():
    def rec(mode, acc, csp, csp0=0.19, admitted_flag=True):
        return {"mode": mode, "admitted": admitted_flag, "test": {"acc": acc}, "csp_energy": csp,
                "csp_energy_init": csp0}
    ready, winners = screen_decision([
        [rec("front_3e4", 0.66, 0.30), rec("front_3e4", 0.66, 0.30), rec("front_3e4", 0.66, 0.26)],
        [rec("front_1e3", 0.70, 0.40), rec("front_1e3", 0.70, 0.40), rec("front_1e3", 0.70, 0.40)],
    ])
    assert [r["mode"] for r in winners] == ["front_1e3"]
    assert all(r["passes"] for r in ready)
    _, none = screen_decision([[rec("front_3e4", 0.50, 0.20)]])
    assert none == []
    _, blocked = screen_decision([[rec("front_3e4", 0.70, 0.40, admitted_flag=False)]])
    assert blocked == []
