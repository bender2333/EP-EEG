"""M26E harness. No session is loaded."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg.m20d import PATHS, build
from ep_eeg.m21e import certificate_now, symmetry_gap
from ep_eeg.m22e import ALPHA_HALF
from ep_eeg.m26e import (
    ALPHA_TAU8, ARM_LOG, ARM_TAU8, EPS, PROMOTE_AT, HALF_SCREEN,
    apply_standardize, build_mubeta, fit_standardize, logpower_raw, prepare,
)


def test_no_e_loader():
    path = Path(__file__).resolve().parent / "m26e.py"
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


def test_tau8_changes_only_alpha():
    assert abs(ALPHA_TAU8 - np.exp(-0.125)) < 1e-15
    assert abs((HALF_SCREEN + 0.025) - PROMOTE_AT) < 1e-15
    g = prepare(1, 0, ARM_TAU8)
    plain = build("spatial_hier", 21100)
    assert np.array_equal(np.asarray(g["lr"].brain.efficacy), np.asarray(plain["lr"].brain.efficacy))
    assert g["alpha"] == ALPHA_TAU8
    assert g["alpha"] != ALPHA_HALF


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


def test_mubeta_copies_free_weights_and_duplicates_sensory():
    plain = build("spatial_hier", 21100)
    wide = build_mubeta(21100)
    shift = 22
    free = _map(plain, sense=False)
    copied = _map(wide, sense=False)
    assert {(a + shift, b + shift): w for (a, b), w in free.items()} == copied
    sense = _map(plain, sense=True)
    wide_sense = _map(wide, sense=True)
    for (a, b), w in sense.items():
        assert wide_sense[(a, b + shift)] == w
        assert wide_sense[(a + shift, b + shift)] == w
    assert len(wide_sense) == 2 * len(sense)
    assert symmetry_gap(wide) == 0.0
    wide["leak"] = np.ones(wide["n"])
    assert certificate_now(wide).get("certified")
    assert wide["ns"] == 44
    assert wide["big"].shape == (3, 4)


def test_standardize_ignores_the_other_split():
    rng = np.random.default_rng(0)
    seg = rng.normal(size=(2, 22, 750))
    raw = logpower_raw(seg)
    assert raw.shape == (2, 11, 44)
    assert np.all(np.isfinite(raw))
    train = raw.reshape(-1, 44)
    mean, std = fit_standardize(train)
    z = apply_standardize(train, mean, std)
    assert np.allclose(z.mean(0), 0.0, atol=1e-8)
    poisoned = np.full_like(train, 1e6)
    mean2, std2 = fit_standardize(train)
    assert np.allclose(mean2, mean) and np.allclose(std2, std)
    assert not np.allclose(fit_standardize(np.concatenate([train, poisoned]))[0], mean)
    assert EPS == 1e-12
