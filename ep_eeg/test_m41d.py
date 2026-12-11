"""M41D harness. Does not score a session."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg.m21e import certificate_now, symmetry_gap
from ep_eeg.m36e import RHO_CAP, free_row_mass, paley_read_signs
from ep_eeg.m38e import ARM_SPLIT, prepare as prepare_m38e
from ep_eeg.m41d import ARM_CAP, ARM_WIDE, CAP, LINE, paley_columns, prepare


def test_locked_constants_and_no_e_loader_in_pack():
    tree = ast.parse((Path(__file__).resolve().parent / "m41d.py").read_text())
    pack = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "pack")
    names = {getattr(n, "id", None) or getattr(n, "attr", None) for n in ast.walk(pack)}
    assert "load_e_session" not in names
    assert ARM_CAP == "m41d_free_row_mass_090_on_m38e"
    assert ARM_WIDE == "m41d_mass_090_big_lake_2x_on_m38e"
    assert abs(CAP - 0.90) < 1e-15 and abs(LINE - 0.7141203703703703) < 1e-15
    assert CAP > RHO_CAP


def test_order_24_paley_extends_the_order_12_read():
    assert np.array_equal(paley_columns(11, 4), paley_read_signs())
    cols = paley_columns(23, 4)
    assert cols.shape == (24, 4)
    assert np.allclose(cols.T @ cols, 24 * np.eye(4))
    assert np.all(cols.sum(0) == 0)


def test_arm1_is_the_m38e_graph_and_the_wide_lake_stays_certified():
    ref = prepare_m38e(1, 0, ARM_SPLIT)
    cap = prepare(1, 0, ARM_CAP)
    assert np.array_equal(np.asarray(ref["lr"].brain.efficacy), np.asarray(cap["lr"].brain.efficacy))
    assert abs(free_row_mass(cap) - 0.7999999999999999) < 1e-15
    wide = prepare(1, 0, ARM_WIDE)
    cert = certificate_now(wide)
    assert wide["big"].shape == (3, 8) and wide["small"].shape == (3, 4) and wide["n"] == 168
    assert cert["certified"] and symmetry_gap(wide) == 0.0
    assert free_row_mass(wide) <= CAP + 1e-8
    assert abs(float(cert["rate"]) - 0.8999999999999999) < 1e-12
