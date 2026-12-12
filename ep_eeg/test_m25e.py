"""M25E harness. No session is loaded."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg.m20d import ETA, build
from ep_eeg.m21e import certificate_now, symmetry_gap
from ep_eeg.m25e import (
    ARM_HETERO, ARM_PLATEAU, DECAY, ETA_MIN, ETA_MAX, PLATEAU, PROMOTE_AT, HALF_SCREEN,
    SPECTRUM, eta_at, prepare, spectrum_vector,
)


def test_no_e_loader():
    path = Path(__file__).resolve().parent / "m25e.py"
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


def test_plateau_then_cosine():
    for t in range(PLATEAU):
        assert eta_at(t) == float(ETA)
    assert abs(eta_at(PLATEAU) - ETA_MAX) < 1e-12
    assert abs(eta_at(PLATEAU + DECAY) - ETA_MIN) < 1e-12
    assert abs((HALF_SCREEN + 0.025) - PROMOTE_AT) < 1e-15
    g = prepare(1, 0, ARM_PLATEAU)
    assert g["alpha_spectrum"] is None
    assert g["lr"].config.eta == float(ETA)
    plain = build("spatial_hier", 21100)
    assert np.array_equal(np.asarray(g["lr"].brain.efficacy), np.asarray(plain["lr"].brain.efficacy))


def test_spectrum_is_per_neuron_and_certificate_clean():
    expect = np.array([np.exp(-1.0), np.exp(-0.5), np.exp(-0.25), np.exp(-1.0 / 8.0)])
    assert np.allclose(SPECTRUM, expect)
    vec = spectrum_vector()
    assert vec.shape == (12,)
    assert np.allclose(vec.reshape(3, 4), np.tile(expect, (3, 1)))
    g = prepare(1, 0, ARM_HETERO)
    plain = build("spatial_hier", 21100)
    assert np.array_equal(np.asarray(g["lr"].brain.efficacy), np.asarray(plain["lr"].brain.efficacy))
    assert symmetry_gap(g) == 0.0
    g["leak"] = np.ones(g["n"])
    assert certificate_now(g).get("certified")
    big = g["big"]
    for lake in range(3):
        for k in range(4):
            flat = int(np.ravel_multi_index((lake, k), big.shape))
            # ravel order matches the stored spectrum
            assert g["big"].ravel()[flat] == big[lake, k]
            assert g["alpha_spectrum"][flat] == SPECTRUM[k]
