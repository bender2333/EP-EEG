"""M42D harness. Does not score a session."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg.m21e import certificate_now, symmetry_gap
from ep_eeg.m36e import RHO_CAP, free_row_mass
from ep_eeg.m42d import (
    ARM_RHYTHM, ARM_WEIBO, BANDS12, BROAD, LINE, WEIBO_KEEP, WEIBO_NAMES, prepare,
)
from ep_eeg.m20c import BANDS8
from eval.t_only_bnci import CHANNEL_NAMES


def test_bands_and_no_e_loader_in_the_iv2a_pack():
    tree = ast.parse((Path(__file__).resolve().parent / "m42d.py").read_text())
    pack = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "pack_rhythm")
    names = {getattr(n, "id", None) or getattr(n, "attr", None) for n in ast.walk(pack)}
    assert "load_e_session" not in names
    assert "load_weibo" not in names
    assert BANDS12[:8] == tuple(BANDS8)
    assert BROAD == ((8.0, 13.0), (13.0, 20.0), (20.0, 30.0), (8.0, 30.0))
    assert len(BANDS12) == 12
    assert abs(LINE - 0.7141203703703703) < 1e-15
    assert ARM_RHYTHM == "m42d_multiscale_12band_on_m38e"
    assert ARM_WEIBO == "m42d_weibo2014_m38e_4class"
    assert WEIBO_KEEP == {1: 0, 2: 1, 4: 2, 7: 3}
    assert all(name in WEIBO_NAMES for name in CHANNEL_NAMES[:22])


def test_192_source_graph_matches_the_m38e_certificate():
    g = prepare(1, 0, 192)
    cert = certificate_now(g)
    assert g["ns"] == 192 and cert["certified"] and symmetry_gap(g) == 0.0
    assert abs(free_row_mass(g) - 0.7999999999999999) < 1e-12
    assert free_row_mass(g) <= RHO_CAP + 1e-8
    narrow = prepare(1, 0, 128)
    assert narrow["ns"] == 128 and certificate_now(narrow)["certified"]
