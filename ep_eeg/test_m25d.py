"""M25D harness. Structural checks do not load a session."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg import m20d as D
from ep_eeg.m23d import build_front, powers
from ep_eeg.m25d import (
    ACC_PROMOTE, ARMS, RMS_TARGET, SLOPE_CHECK, SPATIAL_HIER_SCREEN,
    adapt_sense, neuron_drive_rms, promotes,
)


def test_no_e_loader():
    tree = ast.parse((Path(__file__).resolve().parent / "m25d.py").read_text())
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


def test_promotion_line():
    assert abs(ACC_PROMOTE - (SPATIAL_HIER_SCREEN + 0.03)) < 1e-15
    assert promotes(ACC_PROMOTE)
    assert not promotes(ACC_PROMOTE, certified=False)
    assert not promotes(ACC_PROMOTE - 1e-3)
    assert RMS_TARGET == 1.0 and SLOPE_CHECK == 0.05
    assert set(ARMS) == {
        "spatial_hier_learnable_front_sense_gain",
        "spatial_hier_learnable_front_per_lake_gain",
    }


def _conditioned(seed=2):
    g = build_front(seed)
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(32, 32, 22))
    p = powers(g["W"], x)[0]
    D.condition_sensory(g, p, cap=D.SENSE_CAP)
    return g, x


def test_global_gain_leaves_W_and_restores_drive_rms():
    g, x = _conditioned()
    held = np.array(g["W"], float)
    g["W"] = held * 1.8
    p = powers(g["W"], x)[0]
    eff = np.asarray(g["lr"].brain.efficacy, float)
    blown = float(np.median(neuron_drive_rms(eff, g, p, g["small"].ravel())))
    assert blown != RMS_TARGET
    info = adapt_sense(g, p, RMS_TARGET, per_lake=False)
    assert np.allclose(g["W"], held * 1.8)
    assert abs(info["rms_median"] - RMS_TARGET) < 1e-8
    assert len(info["scales"]) == 1 and info["scales"][0] > 0


def test_one_hot_lake_does_not_move_the_global_median():
    g, x = _conditioned()
    p = powers(g["W"], x)[0]
    eff = np.asarray(g["lr"].brain.efficacy, float).copy()
    hot = g["small"][0]
    sense = (g["path"] == D.PATHS["sense"]) & np.isin(g["post"], hot)
    eff = np.where(sense, eff * 4.0, eff)
    g["lr"].brain = g["lr"].brain.with_parameters(efficacy=eff, bias=np.asarray(g["lr"].brain.bias, float))
    calm = float(np.median(neuron_drive_rms(eff, g, p, g["small"].ravel())))
    assert abs(calm - RMS_TARGET) < 1e-8
    global_info = adapt_sense(g, p, RMS_TARGET, per_lake=False)
    assert abs(global_info["scales"][0] - 1.0) < 1e-8
    assert abs(global_info["rms_per_lake"][0] - 4.0) < 1e-6
    per = adapt_sense(g, p, RMS_TARGET, per_lake=True)
    assert abs(per["scales"][0] - 0.25) < 1e-8
    assert all(abs(s - 1.0) < 1e-8 for s in per["scales"][1:])
    assert all(abs(v - RMS_TARGET) < 1e-8 for v in per["rms_per_lake"])
