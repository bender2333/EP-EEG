"""M30H harness. Structural checks do not load a session."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg.m26e import build_mubeta
from ep_eeg.m28h import car_matrix
from ep_eeg.m29h import row_angles
from ep_eeg.m30h import (
    ARM_2, ARM_4, BANDS2, BANDS4, BARS, THETA, bands_of, build_bands,
    logpower_raw, tangent_rows, tangent_step, u_of,
)


def test_no_e_loader():
    tree = ast.parse((Path(__file__).resolve().parent / "m30h.py").read_text())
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


def test_budgets_and_published_bands():
    assert abs(500 * THETA[ARM_2] - 1.5) < 1e-15
    assert abs(1500 * THETA[ARM_4] - 1.5) < 1e-15
    assert abs(BARS[ARM_2]["line"] - (BARS[ARM_2]["baseline"] + 0.025)) < 1e-15
    assert abs(BARS[ARM_4]["line"] - (BARS[ARM_4]["baseline"] + 0.015)) < 1e-15
    assert abs(BARS[ARM_4]["baseline"] - 0.701388888888889) < 1e-15
    assert u_of(ARM_2) == 500 and u_of(ARM_4) == 1500
    assert bands_of(ARM_2) == ((8.0, 12.0), (13.0, 30.0))
    assert BANDS4 == ((4.0, 8.0), (8.0, 12.0), (13.0, 20.0), (20.0, 30.0))
    assert BANDS2[0] == (8.0, 12.0)


def test_tangent_step_hits_the_angle_and_drops_the_radius():
    rng = np.random.default_rng(0)
    W = car_matrix()
    radial = rng.normal(size=(22, 1)) * W
    assert np.linalg.norm(tangent_rows(radial, W)) < 1e-10
    G = rng.normal(size=(22, 22)) * 50.0
    step, scale, med = tangent_step(G, W, 3e-3)
    assert scale > 0 and abs(med - 3e-3) < 1e-10
    dots = np.sum(step * W, axis=1)
    assert np.max(np.abs(dots)) < 1e-8
    moved = W + step
    from ep_eeg.m29h import project_rows
    target = np.linalg.norm(W, axis=1)
    retracted, nrest = project_rows(moved, target, W)
    assert nrest == 0
    assert np.max(np.abs(np.linalg.norm(retracted, axis=1) - target)) < 1e-12
    per = []
    for i in range(22):
        per.append(row_angles(retracted[i:i + 1], W[i:i + 1])["mean"])
    assert abs(float(np.median(per)) - 3e-3) < 1e-10
    assert max(per) < 0.05
    step2, _, med2 = tangent_step(G, W, 1e-3)
    assert abs(med2 - 1e-3) < 1e-10
    assert np.linalg.norm(step2) < np.linalg.norm(step)


def test_car_logpower_and_two_band_graph():
    rng = np.random.default_rng(1)
    seg = rng.normal(size=(2, 22, 750))
    raw2 = logpower_raw(seg, BANDS2)
    raw4 = logpower_raw(seg, BANDS4)
    assert raw2.shape == (2, 11, 44) and raw4.shape == (2, 11, 88)
    assert np.all(np.isfinite(raw2)) and np.all(np.isfinite(raw4))
    wide = build_bands(21100, 2)
    plain = build_mubeta(21100)
    assert wide["ns"] == 44 and np.array_equal(np.asarray(wide["lr"].brain.efficacy),
                                               np.asarray(plain["lr"].brain.efficacy))
    four = build_bands(21100, 4)
    assert four["ns"] == 88
