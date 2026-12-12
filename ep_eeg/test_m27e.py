"""M27E harness. No session is loaded."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg.m20d import PATHS, build
from ep_eeg.m21e import certificate_now, symmetry_gap
from ep_eeg.m22e import ALPHA_HALF
from ep_eeg.m26e import MU_BAND, BETA_BAND, build_mubeta, logpower_raw as log2
from ep_eeg.m27e import (
    ARM_A0, ARM_4, BANDS4, BASELINE, PROMOTE_AT, U1500_AT,
    build_bands, logpower_raw, prepare,
)


def test_no_e_loader():
    path = Path(__file__).resolve().parent / "m27e.py"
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


def test_lines_and_alpha0_graph():
    assert abs(PROMOTE_AT - (BASELINE + 0.025)) < 1e-15
    assert abs(U1500_AT - (BASELINE + 0.015)) < 1e-15
    g = prepare(1, 0, ARM_A0)
    wide = build_mubeta(21100)
    assert g["alpha"] == 0.0
    assert np.array_equal(np.asarray(g["lr"].brain.efficacy), np.asarray(wide["lr"].brain.efficacy))
    carried = prepare(1, 0, "bsl_carry_logpower_mubeta_u1500")
    assert carried["alpha"] == ALPHA_HALF


def _map(g, sense=None):
    eff = np.asarray(g["lr"].brain.efficacy, float)
    out = {}
    for i, (a, b) in enumerate(zip(g["pre"], g["post"])):
        is_sense = int(g["path"][i]) == PATHS["sense"]
        if sense is True and not is_sense:
            continue
        if sense is False and is_sense:
            continue
        out[(int(a), int(b))] = float(eff[i])
    return out


def test_four_bands_copy_free_weights_and_match_two_band_features():
    plain = build("spatial_hier", 21100)
    wide = build_bands(21100, 4)
    two = build_bands(21100, 2)
    assert np.array_equal(np.asarray(two["lr"].brain.efficacy), np.asarray(build_mubeta(21100)["lr"].brain.efficacy))
    shift = 66
    free = _map(plain, sense=False)
    assert {(a + shift, b + shift): w for (a, b), w in free.items()} == _map(wide, sense=False)
    sense = _map(plain, sense=True)
    wide_sense = _map(wide, sense=True)
    for (a, b), w in sense.items():
        for band in range(4):
            assert wide_sense[(a + band * 22, b + shift)] == w
    assert wide["ns"] == 88 and wide["big"].shape == (3, 4)
    wide["leak"] = np.ones(wide["n"])
    assert symmetry_gap(wide) == 0.0
    assert certificate_now(wide).get("certified")
    rng = np.random.default_rng(0)
    seg = rng.normal(size=(2, 22, 750))
    assert np.allclose(logpower_raw(seg, (MU_BAND, BETA_BAND)), log2(seg))
    four = logpower_raw(seg, BANDS4)
    assert four.shape == (2, 11, 88)
    assert np.all(np.isfinite(four))
    g = prepare(1, 0, ARM_4)
    assert g["alpha"] == ALPHA_HALF and g["ns"] == 88
