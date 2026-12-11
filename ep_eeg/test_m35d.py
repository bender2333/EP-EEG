"""M35D harness. Does not load a session."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg.m21c import build_sources
from ep_eeg.m21e import certificate_now, symmetry_gap
from ep_eeg.m35d import ARM_BAND, ARM_LW, BANDS10, BANDS8, GAMMA, N_SRC, prepare
from ep_eeg.m36e import RHO_CAP, apply_wta, free_row_mass


def test_no_e_loader_and_the_bands_stop_at_44():
    tree = ast.parse((Path(__file__).resolve().parent / "m35d.py").read_text())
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
    assert BANDS8[0] == (4.0, 8.0) and BANDS8[-1] == (32.0, 36.0) and len(BANDS8) == 8
    assert BANDS10[0] == (4.0, 8.0) and BANDS10[-1] == (40.0, 44.0) and len(BANDS10) == 10
    assert (36.0, 40.0) in BANDS10 and (40.0, 44.0) in BANDS10
    assert (44.0, 48.0) not in BANDS10
    assert N_SRC[ARM_BAND] == 80 and N_SRC[ARM_LW] == 64
    assert GAMMA == 0.05
    assert ARM_BAND == "m35d_10band_4_44hz_laplacian_wta"
    assert ARM_LW == "m35d_ledoit_wolf_adaptive_shrinkage_8band_wta"


def test_eighty_sources_keep_the_wta_certificate():
    g = prepare(1, 0, ARM_BAND)
    assert g["ns"] == 80
    assert g["lr"].config.centered is True
    assert g["lr"].config.decay == 0.0
    assert symmetry_gap(g) == 0.0
    rho = free_row_mass(g)
    assert rho <= RHO_CAP + 1e-8
    cert = certificate_now(g)
    assert cert["certified"] is True
    # the same outlet on 64 sources is the M36E arm
    g64 = apply_wta(build_sources(21001, 64))
    g64["leak"] = np.ones(g64["n"], float)
    assert abs(free_row_mass(g64) - rho) < 1e-9
