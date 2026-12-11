"""M19C structural checks. They do not load a session."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg.m19c_common import ACC_GAIN, ARM_ORDER, FB8, LDA_GAIN, MUBETA, choose, passes
from ep_eeg.m19c_net import log_pool, log_pool_slope


def test_no_e_loader():
    root = Path(__file__).resolve().parent
    bad = ("load_e_session", "load_subject_gate", "holdout", "EPEEG_GATE", "m18_synth", "make_synthetic")
    for path in root.glob("m19c_*.py"):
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


def test_bands_and_log_slope():
    assert FB8 == tuple((float(lo), float(lo + 4)) for lo in range(4, 36, 4))
    assert MUBETA == ((8.0, 12.0), (16.0, 24.0))
    v = np.linspace(-30.0, 30.0, 6001)
    slope = log_pool_slope(v)
    assert np.all(np.isfinite(slope))
    assert slope.max() <= 0.5 + 1e-9
    grad = (log_pool(v[2:]) - log_pool(v[:-2])) / (v[2:] - v[:-2])
    assert np.allclose(grad, slope[1:-1], atol=1e-5)


def test_promotion_rule():
    c_acc, c_lda = 0.45, 0.65
    assert passes(c_acc + ACC_GAIN, c_lda, c_acc, c_acc, c_lda)
    assert not passes(c_acc + ACC_GAIN - 1e-4, c_lda, c_acc + 1, c_acc, c_lda)
    assert passes(c_acc, c_lda + LDA_GAIN, c_acc + ACC_GAIN, c_acc, c_lda)
    assert not passes(c_acc, c_lda + LDA_GAIN, c_acc + ACC_GAIN - 1e-4, c_acc, c_lda)
    assert not passes(c_acc + 0.02, c_lda + 0.10, c_acc + 0.02, c_acc, c_lda)
    rows = [
        {"arm": "log", "acc": 0.50, "lda": 0.66},
        {"arm": "mubeta", "acc": 0.49, "lda": 0.80},
        {"arm": "fbank", "acc": 0.40, "lda": 0.90},
    ]
    assert choose(rows) == "mubeta"
    assert choose([{"arm": "log_rms", "acc": 0.50, "lda": 0.70},
                   {"arm": "log", "acc": 0.50, "lda": 0.70}]) == "log"
    assert choose([]) is None


def test_broadband_matches_arm_c_and_log_pool_is_certified():
    from ep_eeg import m14 as M
    from ep_eeg.m19c_net import build_graph, install_log, prepare
    base = M.build("C", 14500, eta=0.3)
    custom = build_graph(1, 14500, "tanh", eta=0.3)
    assert np.array_equal(base["conn"].pre, custom["conn"].pre)
    assert np.array_equal(base["conn"].post, custom["conn"].post)
    assert np.allclose(base["lr"].brain.efficacy, custom["lr"].brain.efficacy)
    assert np.array_equal(base["pools"], custom["pools"])
    logged = prepare("log", 1, 0)
    plain = M.build("C", 14500 + 100, eta=0.3)
    assert np.allclose(logged["lr"].brain.efficacy, plain["lr"].brain.efficacy)
    assert M.certificate(logged).get("certified")
    assert M.certificate(build_graph(2, 1, "log")).get("certified")
    drive = np.zeros((2, logged["n"]))
    eq = logged["lr"].brain.equilibrate(drive, budget=3, tolerance=1e-5, damping=3)
    v = np.asarray(eq.state.v)
    s = np.asarray(eq.state.activation)
    idx = np.asarray(logged["pools"])
    assert np.allclose(s[:, idx], log_pool(v[:, idx]))
