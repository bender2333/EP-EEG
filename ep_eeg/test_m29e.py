"""M29E harness. No session is loaded."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg.m21e import certificate_now, symmetry_gap
from ep_eeg.m22e import ALPHA_HALF
from ep_eeg.m27e import build_bands
from ep_eeg.m29e import (
    ARM_7, ARM_A0, ARM_R, BANDS7, BASELINE, N_RHYTHM, PROMOTE_AT, SEVEN_AT,
    build_rhythm, prepare,
)


def test_no_e_loader():
    path = Path(__file__).resolve().parent / "m29e.py"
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


def test_lines_and_seven_band_width():
    assert PROMOTE_AT == BASELINE + 0.015
    assert SEVEN_AT == 0.710
    assert SEVEN_AT < PROMOTE_AT
    g0 = prepare(1, 0, ARM_A0)
    g7 = prepare(1, 0, ARM_7)
    assert g0["alpha"] == 0.0 and g0["ns"] == 88
    assert np.array_equal(np.asarray(g0["lr"].brain.efficacy), np.asarray(build_bands(21100, 4)["lr"].brain.efficacy))
    assert g7["alpha"] == ALPHA_HALF and g7["ns"] == 22 * 7
    assert BANDS7[0] == (4.0, 8.0) and BANDS7[-1] == (28.0, 32.0)
    assert len(BANDS7) == 7


def test_rhythm_lakes_are_private_and_certified():
    g = build_rhythm(21100)
    assert g["small"].shape == (N_RHYTHM, 4)
    assert g["big"].shape == (N_RHYTHM, 4)
    assert g["ns"] == 88
    sense = g["path"] == 0
    pre, post = g["pre"][sense], g["post"][sense]
    for a, b in zip(pre, post):
        lake = int(a) // 22
        assert lake == int(np.where(g["small"] == int(b))[0][0])
    # matched bridge: small.ravel()[k] is tied to big.ravel()[k]
    assert symmetry_gap(g) == 0.0
    g["leak"] = np.ones(g["n"])
    assert certificate_now(g).get("certified")
    carried = prepare(1, 0, ARM_R)
    assert carried["alpha"] == ALPHA_HALF
    assert carried["big"].size == 16
