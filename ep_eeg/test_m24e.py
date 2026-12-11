"""M24E harness. No session is loaded."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg.m20d import build
from ep_eeg.m21e import certificate_now, symmetry_gap
from ep_eeg.m24e import (
    ARM_COSINE, ARM_DIFF, COSINE_T, ETA_MAX, ETA_MIN, PROMOTE_AT, HALF_SCREEN,
    balance_readout_signs, cap_readout, eta_at, prepare, project_diff, readout_balance,
    repair_signs, zero_sum_readout,
)


def test_no_e_loader():
    path = Path(__file__).resolve().parent / "m24e.py"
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


def test_cosine_endpoints():
    assert abs(eta_at(0) - ETA_MAX) < 1e-12
    assert abs(eta_at(COSINE_T) - ETA_MIN) < 1e-12
    mid = ETA_MIN + 0.5 * (ETA_MAX - ETA_MIN)
    assert abs(eta_at(COSINE_T / 2) - mid) < 1e-12
    assert abs((HALF_SCREEN + 0.025) - PROMOTE_AT) < 1e-15
    g = prepare(1, 0, ARM_COSINE)
    assert abs(g["lr"].config.eta - 0.3) < 1e-15
    assert abs(g["lr"].config.eta_bias - 0.03) < 1e-15


def _signs_of(pattern):
    return repair_signs([1.0 if bit else -1.0 for bit in pattern])


def test_every_sign_pattern_becomes_balanced():
    for bits in range(16):
        pattern = [bool(bits & (1 << i)) for i in range(4)]
        fixed = _signs_of(pattern)
        assert abs(float(fixed.sum())) < 1e-12
        assert int(np.sum(fixed > 0)) == 2


def test_diff_init_keeps_mass_and_certificate():
    plain = build("spatial_hier", 21100)
    diff = prepare(1, 0, ARM_DIFF)
    # prepare uses seed 21000 + 100 + 0 = 21100
    assert 21000 + 100 * 1 + 0 == 21100
    eff_p = np.asarray(plain["lr"].brain.efficacy, float)
    eff_d = np.asarray(diff["lr"].brain.efficacy, float)
    read = plain["path"] == 4
    assert np.allclose(eff_p[~read], eff_d[~read])
    assert np.allclose(np.abs(eff_p[read]), np.abs(eff_d[read]))
    bal = readout_balance(diff)
    assert bal["max_abs_column_sum"] < 1e-12
    assert abs(bal["bias_sum"]) < 1e-12
    assert symmetry_gap(diff) < 1e-12
    diff_cert = certificate_now(diff)
    assert diff_cert.get("certified")
    # a common-mode kick is removed, and a huge readout edge is scaled back under the cap
    eff = eff_d.copy()
    index = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(diff["pre"], diff["post"])) if read[i]}
    b0 = int(diff["big"].ravel()[0])
    outs = [int(c) for c in diff["out"]]
    for c in outs:
        eff[index[(b0, c)]] += 0.2
        eff[index[(c, b0)]] += 0.2
    eff[index[(b0, outs[0])]] += 5.0
    eff[index[(outs[0], b0)]] += 5.0
    diff["lr"].brain = diff["lr"].brain.with_parameters(efficacy=eff, bias=np.asarray(diff["lr"].brain.bias, float) + 1.0)
    assert project_diff(diff)
    bal = readout_balance(diff)
    assert bal["max_abs_column_sum"] < 1e-9
    assert abs(bal["bias_sum"]) < 1e-9
    assert symmetry_gap(diff) < 1e-12
    assert certificate_now(diff).get("certified")
    assert cap_readout(diff) is False
    assert zero_sum_readout(diff) is False
