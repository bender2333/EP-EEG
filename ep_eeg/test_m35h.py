"""M35H harness. Structural checks do not load a session."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg.m35h import (
    ARM_BMI, ARM_JAD, GAMMA, N_FILTERS, N_SRC, U, fit_jad, mutual_info, openbmi_names,
    openbmi_neighbors, pham_jad,
)
from ep_eeg.m38e import CHANNELS


def test_no_e_loader():
    tree = ast.parse((Path(__file__).resolve().parent / "m35h.py").read_text())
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
    assert "iv2a_T" in constants and "lee2019_mi" in constants


def test_protocol_constants():
    assert U == 1500 and N_SRC == 128 and N_FILTERS == 8
    assert abs(GAMMA - 0.05) < 1e-15
    assert ARM_JAD.startswith("m35h_jad") and ARM_BMI.startswith("m35h_openbmi")
    names = openbmi_names()
    assert "FCz" not in names and len(names) == 21
    assert names == tuple(c for c in CHANNELS if c != "FCz")
    table = openbmi_neighbors()
    assert len(table) == 21
    fz = names.index("Fz")
    assert {names[j] for j in table[fz]} == {"FC1", "FC2"}


def test_jad_recovers_a_known_diagonalizer():
    rng = np.random.default_rng(0)
    mix = rng.normal(size=(6, 6))
    covs = []
    for _ in range(4):
        scale = rng.uniform(0.2, 3.0, size=6)
        covs.append(mix @ np.diag(scale) @ mix.T)
    covs = np.stack(covs)
    V = pham_jad(covs, n_iter=40)
    diag = np.einsum("ij,cjk,lk->cil", V, covs, V)
    off = diag.copy()
    for c in range(4):
        np.fill_diagonal(off[c], 0.0)
    assert np.max(np.abs(off)) < 1e-6 * np.max(np.abs(diag))
    x = rng.normal(size=(40, 6, 20))
    y = np.repeat(np.arange(4), 10)
    # fit_jad needs bandpass at 250 Hz; build a long enough segment directly via class path
    filters = []
    from ep_eeg.m35h import class_covariances
    cov = class_covariances(x, y, 4, 0.05)
    rows = pham_jad(cov)
    score = mutual_info(rows, cov)
    assert score.shape == (6,)
    assert np.all(np.isfinite(score))
