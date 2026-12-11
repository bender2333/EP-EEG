"""M36H harness. The sign-flip check does not load a session."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg.m36e import sign_flip
from ep_eeg.m36h import (
    ARM_SCALE, ARM_XFER, N_SUBJECTS, U, U_PRE, accuracy_sign_flip, openbmi_names,
    openbmi_neighbors, restore_outlets, snapshot_outlets,
)
from ep_eeg.m38e import ARM_SPLIT, CHANNELS, prepare


def test_no_e_loader():
    tree = ast.parse((Path(__file__).resolve().parent / "m36h.py").read_text())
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
    assert "lee2019_mi" in constants and "iv2a_T" in constants


def test_protocol_is_locked():
    assert U == 1500 and U_PRE == 1500 and N_SUBJECTS == 54
    assert ARM_SCALE.startswith("m36h_openbmi_54")
    assert ARM_XFER.startswith("m36h_openbmi_pretrain")
    names = openbmi_names()
    assert len(names) == 21 and "FCz" not in names
    assert names == tuple(c for c in CHANNELS if c != "FCz")
    table = openbmi_neighbors()
    assert {names[j] for j in table[names.index("Fz")]} == {"FC1", "FC2"}


def test_integer_sign_flip_matches_enumeration():
    rng = np.random.default_rng(0)
    for n, denom in ((9, 96), (10, 200)):
        ep = rng.integers(0, denom + 1, size=n)
        base = rng.integers(0, denom + 1, size=n)
        got = accuracy_sign_flip(ep, base, denom)
        ref = sign_flip((ep - base) / denom)
        assert got["win"] == ref["win"] and got["loss"] == ref["loss"] and got["tie"] == ref["tie"]
        assert abs(got["p"] - ref["p"]) < 1e-12
        assert abs(got["mean"] - ref["mean"]) < 1e-12


def test_outlet_reset_restores_the_readout_only():
    g = prepare(1, 0, ARM_SPLIT)
    snap = snapshot_outlets(g)
    eff = np.asarray(g["lr"].brain.efficacy, float).copy()
    bias = np.asarray(g["lr"].brain.bias, float).copy()
    eff[snap["mask"]] += 0.25
    bias[snap["out"]] += 0.5
    small = g["small"].ravel()
    bias[small] += 0.125
    g["lr"].brain = g["lr"].brain.with_parameters(efficacy=eff, bias=bias)
    restore_outlets(g, snap)
    back = np.asarray(g["lr"].brain.efficacy, float)
    back_b = np.asarray(g["lr"].brain.bias, float)
    assert np.allclose(back[snap["mask"]], snap["eff"][snap["mask"]])
    assert np.allclose(back_b[snap["out"]], snap["bias"][snap["out"]])
    assert np.allclose(back_b[small], bias[small])
