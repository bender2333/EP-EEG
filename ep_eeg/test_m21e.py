"""M21E harness. No session is loaded and nothing is trained on EEG."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg.m21e import ALPHA, G_SOFT, certificate_now, leak_step, leak_vector, prepare, project_g, symmetry_gap
from ep_eeg.m20d import build, project


def test_no_e_loader():
    path = Path(__file__).resolve().parent / "m21e.py"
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


def test_constants_and_masks():
    assert G_SOFT == 0.5
    assert abs(ALPHA - np.exp(-0.5)) < 1e-15
    g = prepare(1, 0, "bsl_soft_small")
    assert np.all(leak_vector(g, "bsl_soft_small")[g["small"].ravel()] == 0.5)
    assert np.all(leak_vector(g, "bsl_soft_small")[g["big"].ravel()] == 1.0)
    assert np.all(leak_vector(g, "bsl_soft_big")[g["big"].ravel()] == 0.5)
    assert np.all(leak_vector(g, "bsl_soft_big")[g["small"].ravel()] == 1.0)
    assert np.all(leak_vector(g, "bsl_carry_shuffled") == 1.0)
    assert g["arm"] == "spatial_hier"


def test_soft_leak_stays_certified_and_symmetric():
    for arm in ("bsl_soft_small", "bsl_soft_big"):
        g = prepare(1, 0, arm)
        project_g(g)
        cert = certificate_now(g)
        assert cert.get("certified"), arm
        assert symmetry_gap(g) < 1e-12


def test_unit_leak_matches_spatial_hier_step():
    g_raw = build("spatial_hier", 21100, eta=0.3)
    g_wrap = build("spatial_hier", 21100, eta=0.3)
    g_wrap["leak"] = np.ones(g_wrap["n"])
    rng = np.random.default_rng(4)
    X = rng.normal(scale=0.2, size=(4, g_raw["ns"]))
    y = np.array([0, 1, 2, 3])
    from ep_eeg.m20d import drive_of
    with np.errstate(over="ignore"):
        g_raw["lr"].step(drive_of(g_raw, X), y)
        project(g_raw)
        leak_step(g_wrap, drive_of(g_wrap, X), y)
    a = np.asarray(g_raw["lr"].brain.efficacy)
    b = np.asarray(g_wrap["lr"].brain.efficacy)
    assert np.allclose(a, b, rtol=0, atol=1e-8)
    assert symmetry_gap(g_wrap) < 1e-12
