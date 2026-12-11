"""M42E harness. The training module does not load an E session."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg import m21e as E
from ep_eeg.m26e import EPS
from ep_eeg.m36e import free_row_mass
from ep_eeg.m37e import halves
from ep_eeg.m42e import (
    ARM_JOINT, ARM_WARM, ETA_W, LAMBDA_W, LINE, M38_LINE, apply_spatial, dlog_band, prepare,
)
from ep_eeg import m20d as D


def test_no_e_loader_spatial_step_and_logpower_derivative():
    path = Path(__file__).resolve().parent / "m42e.py"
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
    assert ETA_W == 0.01 and LAMBDA_W == 0.001
    assert LINE == 0.7102623456790123 and M38_LINE == 0.7141203703703703
    g = prepare(1, 0)
    assert g["ns"] == 128 and E.certificate_now(g).get("certified") is True
    assert E.symmetry_gap(g) == 0.0 and free_row_mass(g) <= 0.80 + 1e-8
    first, second = halves(g)
    sense = g["path"] == D.PATHS["sense"]
    for pre, post, is_sense in zip(g["pre"], g["post"], sense):
        if is_sense:
            allowed = first if int(pre) % 2 == 0 else second
            assert int(post) in allowed
    rng = np.random.default_rng(0)
    sw = rng.normal(size=(11, 22, 30))
    W = rng.normal(size=(8, 22))
    analytic = dlog_band(sw, W)
    num = analytic.copy()
    W2 = W.copy()
    W2[3, 4] += 1e-5
    proj = np.einsum("ict,kc->kit", sw, W)
    proj2 = np.einsum("ict,kc->kit", sw, W2)
    power = np.mean(proj * proj, axis=-1)
    power2 = np.mean(proj2 * proj2, axis=-1)
    num[3, :, 4] = (np.log(EPS + power2[3]) - np.log(EPS + power[3])) / 1e-5
    assert np.allclose(analytic[3, :, 4], num[3, :, 4], rtol=1e-4, atol=1e-5)
    W0 = rng.normal(size=(2, 2, 4))
    moved = apply_spatial(W0, rng.normal(size=W0.shape), W0)
    assert np.allclose(np.linalg.norm(moved, axis=-1), np.linalg.norm(W0, axis=-1))
    assert ARM_JOINT != ARM_WARM
