"""M19B harness. Structural checks do not load a session."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg.m19b import (BUDGETS, CANDIDATES, GRAPH, STEP, annotate_nudge, build_mode,
                         outlet_stats, select_promoted)


def test_no_e_loader():
    path = Path(__file__).resolve().parent / "m19b.py"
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


def test_budgets_are_the_preregistered_ones():
    assert BUDGETS["strong_skip"] == {"pool": 0.60, "read": 0.05, "lat": 0.05, "out": 0.20, "skip": 0.45}
    assert BUDGETS["nolake_strong"] == {"pool": 0.62}
    assert GRAPH["skip_rms"] == "C_skip" and STEP["skip_rms"] == "rms_mom"
    assert GRAPH["nolake_rms"] == "C_nolake" and STEP["nolake_rms"] == "rms_mom"
    assert STEP["strong_skip"] == "ep" and STEP["C"] == "ep"
    assert CANDIDATES == ("skip_rms", "nolake_rms", "strong_skip", "nolake_strong")


def test_outlet_margin_and_confusion():
    pack = {"y": np.array([0, 1]), "pred": np.array([0, 0]), "rejected": np.array([False, True]),
            "outlet_mean": np.array([[0.2, 0.1, 0.0, 0.0], [0.0, 0.05, 0.2, 0.0]], float)}
    stats = outlet_stats(pack)
    assert stats["margin_mean"] == np.float64(0.1) or abs(stats["margin_mean"] - 0.1) < 1e-12
    assert stats["n_margin"] == 1
    assert stats["rejected_trials"] == 1
    assert stats["confusion"] == [[1, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
    assert stats["recall"][0] == 1.0
    assert stats["recall"][1] == 0.0
    assert abs(stats["margin_positive_fraction"] - 1.0) < 1e-12


def test_two_hop_product_is_the_short_path():
    mech = annotate_nudge({"hop_gain": {"outlet->pool": 0.1, "pool->front": 0.02,
                                        "outlet->column": 0.5, "column->pool": 0.5},
                           "layers": {"front": {"abs_delta": 1e-5}, "outlet": {"abs_delta": 1e-3}}})
    assert abs(mech["product_two_hop"] - 0.002) < 1e-12
    assert abs(mech["product_three_hop"] - 0.005) < 1e-12
    assert mech["backward_path"] == "outlet->pool->front"
    assert abs(mech["backward_product"] - 0.002) < 1e-12
    assert abs(mech["delta_front_over_outlet"] - 0.01) < 1e-12


def test_promotion_cap_and_tie():
    arms = [
        {"mode": "skip_rms", "mean_acc": 0.50, "mean_product": 1e-4, "passes_gate": True},
        {"mode": "nolake_rms", "mean_acc": 0.49, "mean_product": 1e-3, "passes_gate": True},
        {"mode": "strong_skip", "mean_acc": 0.40, "mean_product": 1.0, "passes_gate": True},
        {"mode": "nolake_strong", "mean_acc": 0.60, "mean_product": 1e-6, "passes_gate": False},
    ]
    # 0.50 and 0.49 differ by less than 0.02, so the larger product (nolake_rms) is first.
    # strong_skip is more than 0.02 below either, and the cap keeps it out.
    picked = [a["mode"] for a in select_promoted(arms)]
    assert picked == ["nolake_rms", "skip_rms"]


def test_reallocated_graphs_stay_inside_the_cap():
    from ep_eeg import m14 as M
    saved = dict(M.BUDGET_INIT)
    for mode, front in (("strong_skip", 0.022358581823476293), ("nolake_strong", 0.023136788235087514)):
        g = build_mode(mode, 1, 0)
        cert = M.certificate(g)
        assert cert["certified"]
        eff = np.asarray(g["lr"].brain.efficacy, float)
        c = g["conn"]
        inc = np.bincount(c.post, np.abs(eff) * g["lip"][c.pre] * g["ff"], minlength=g["n"])
        ns = g["ns"]
        assert float(inc[ns:ns + M.NL * M.P].max()) == front or abs(float(inc[ns:ns + M.NL * M.P].max()) - front) < 1e-12
        assert float(inc[ns:].max()) <= 0.8 + 1e-9
    assert M.BUDGET_INIT == saved
