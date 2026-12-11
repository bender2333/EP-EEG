"""M20G structural checks. They do not load a session."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg.m20g_graphs import RHO_CAP, build_big_small, build_star
from ep_eeg.m20g_resolvent import cosine, jacobian, local_index, resolvent_metrics


def test_no_e_loader():
    root = Path(__file__).resolve().parent
    bad = ("load_e_session", "load_subject_gate", "holdout", "EPEEG_GATE")
    for path in (root / "m20g_graphs.py", root / "m20g_resolvent.py", root / "m20g_run.py"):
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
        for name in bad:
            assert name not in names and name not in constants, path.name


def test_resolvent_matches_finite_difference():
    import cadence as cd
    from cadence.learning import evenodd_neuron_model
    n = 3
    pre = np.array([0, 1, 1, 2])
    post = np.array([1, 0, 2, 1])
    eff = np.array([0.4, 0.1, 0.2, 0.25])
    order = np.lexsort((pre, post))
    pre, post, eff = pre[order], post[order], eff[order]
    conn = cd.Connectome.from_synapses(n, pre=pre, post=post)
    model = evenodd_neuron_model(np.ones(n), np.zeros(n), dt=0.5)
    brain = cd.NeuralGraph(conn, model, efficacy=eff, bias=np.array([0.0, 0.05, -0.02]))
    drive = np.zeros((1, n))
    drive[0, 0] = 0.15
    eq = brain.equilibrate(drive, budget=8000, tolerance=1e-12, damping=0)
    v = np.asarray(eq.state.v)[0]
    eps = 1e-5
    drive[0, 2] += eps
    eq2 = brain.equilibrate(drive, budget=8000, tolerance=1e-12, damping=0, state=eq.state)
    dv = (np.asarray(eq2.state.v)[0] - v) / eps
    g = {"n": n, "ns": 0, "conn": conn, "lr": type("L", (), {"brain": brain})()}
    J, ids = jacobian(g, model.slope_at(v))
    pred = np.linalg.solve(np.eye(n) - J, np.array([0.0, 0.0, 1.0]))
    assert cosine(dv[ids], pred) > 0.999999
    assert np.max(np.abs(dv[ids] - pred)) < 1e-6


def test_star_credit_and_certificate():
    g = build_star()
    L = g["model"].lipschitz_per_neuron(g["n"])
    J, ids = jacobian(g, L)
    # structural absolute matrix: Lipschitz slope is positive, weights are positive
    m = resolvent_metrics(J, local_index(ids, g["filters"]), local_index(ids, g["out"]))
    assert m["epsilon"] >= 0.40
    assert m["delta"] >= 0.02
    assert m["rho_inf"] <= RHO_CAP + 1e-9
    assert m["gap"] > 0.05
    import cadence as cd
    cert = cd.certificate(g["lr"].brain, sources=range(g["ns"]))
    assert cert.certified
    assert cert.weighted_row_mass_free <= RHO_CAP + 1e-9
    assert abs(cert.weighted_row_mass_free - m["rho_inf"]) < 1e-8


def test_big_small_keeps_the_cap_and_beats_equal_share():
    g = build_big_small()
    L = g["model"].lipschitz_per_neuron(g["n"])
    J, ids = jacobian(g, L)
    m = resolvent_metrics(J, local_index(ids, g["filters"]), local_index(ids, g["out"]))
    assert m["epsilon"] >= 0.15
    assert m["rho_inf"] <= RHO_CAP + 1e-9
    assert m["n_filters"] == 22 * 32
    assert m["column_mass_mean"] <= m["mass_bound"] * (1 + 1e-8)
    import cadence as cd
    cert = cd.certificate(g["lr"].brain, sources=range(g["ns"]))
    assert cert.certified
    assert cert.weighted_row_mass_free <= RHO_CAP + 1e-9
