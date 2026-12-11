"""M20E harness. These checks do not load a session and do not train on EEG."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg.m20e import ALPHA, G_SMALL, G_SOFT, TAU_ENV, DT_WIN, leak_vector, prepare, project_g, symmetry_gap
from ep_eeg.m20e import baseline_step, leak_step


def test_no_e_loader():
    root = Path(__file__).resolve().parent
    bad = ("load_e_session", "load_subject_gate", "holdout", "EPEEG_GATE")
    path = root / "m20e.py"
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
        assert name not in names and name not in constants


def test_constants_match_the_prereg():
    assert G_SMALL == 5.0
    assert G_SOFT == 0.2
    assert abs(ALPHA - np.exp(-0.5)) < 1e-15
    assert abs(DT_WIN / TAU_ENV - 0.5) < 1e-15


def test_leak_masks_and_unit_leak_is_one():
    g = prepare("C", 1, 0)
    assert np.all(leak_vector(g, "C") == 1.0)
    stiff = leak_vector(g, "stiff_local")
    soft = leak_vector(g, "soft_front")
    role_front = np.asarray(g["entry"]).ravel()
    assert np.all(stiff[role_front] == 5.0)
    assert np.all(stiff[g["pools"]] == 5.0)
    assert np.all(stiff[g["cols"]] == 1.0)
    assert np.all(stiff[g["out"]] == 1.0)
    assert np.all(stiff[:g["ns"]] == 1.0)
    assert np.all(soft[role_front] == 0.2)
    assert np.all(soft[g["pools"]] == 1.0)
    assert symmetry_gap(g) < 1e-12


def test_tau_does_not_move_the_fixed_point_and_g_does():
    """Harness only: a tiny symmetric system, not EEG and not a training result."""
    rng = np.random.default_rng(0)
    n = 8
    raw = rng.normal(scale=0.05, size=(n, n))
    W = 0.5 * (raw + raw.T)
    g = np.array([5.0, 5.0, 5.0, 5.0, 1.0, 1.0, 1.0, 1.0])
    drive = rng.normal(size=n) * 0.1

    def rho(v):
        return np.tanh(v / 2.0)

    def flow(v, leak, tau):
        return (-leak * v + W @ rho(v) + drive) / tau

    def relax(leak, tau, step, n_step):
        v = np.zeros(n)
        for _ in range(n_step):
            v = v + step * flow(v, leak, tau)
        return v

    v_slow = relax(g, np.array([0.2, 0.2, 0.2, 0.2, 1, 1, 1, 1]), 0.02, 40000)
    v_fast = relax(g, np.ones(n), 0.02, 40000)
    assert np.max(np.abs(flow(v_slow, g, np.ones(n)))) < 1e-6
    assert np.max(np.abs(v_slow - v_fast)) < 1e-4
    v_unit = relax(np.ones(n), np.ones(n), 0.05, 20000)
    assert np.max(np.abs(v_slow - v_unit)) > 1e-3


def test_unit_leak_step_matches_cadence_and_stays_symmetric():
    g_cad = prepare("C", 1, 0)
    g_wrap = prepare("C", 1, 0)
    rng = np.random.default_rng(2)
    X = rng.normal(scale=0.2, size=(4, g_cad["ns"]))
    y = np.array([0, 1, 2, 3])
    baseline_step(g_cad, X, y)
    leak_step(g_wrap, X, y)
    a = np.asarray(g_cad["lr"].brain.efficacy)
    b = np.asarray(g_wrap["lr"].brain.efficacy)
    assert np.allclose(a, b, rtol=0, atol=1e-8)
    assert symmetry_gap(g_wrap) < 1e-12
    # g = 1 makes the scaled projection the same map as the arm-C projection
    assert project_g(g_wrap) in (True, False)
    assert np.allclose(np.asarray(g_cad["lr"].brain.efficacy), np.asarray(g_wrap["lr"].brain.efficacy), atol=1e-8)
