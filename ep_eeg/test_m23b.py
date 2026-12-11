"""M23B structural checks. They do not train."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg.m23b import BAND_BUDGET, CHO_SUBJECTS, build_bridged


def test_no_iv2a_e_url_and_locked_cohort():
    text = Path(__file__).with_name("m23b.py").read_text()
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            assert "001-2014/A" not in node.value
    assert CHO_SUBJECTS == tuple(range(1, 21))
    assert abs(BAND_BUDGET["band_local"] + BAND_BUDGET["adjacent"] + BAND_BUDGET["band_big"] - 0.20) < 1e-12


def test_adjacent_bridges_are_only_neighbors():
    from ep_eeg.m21e import certificate_now, symmetry_gap
    from ep_eeg.m36e import free_row_mass
    g = build_bridged(21000)
    assert g["small"].shape == (3, 4)
    assert g["band"].shape == (8, 4)
    assert certificate_now(g)["certified"]
    assert symmetry_gap(g) == 0.0
    assert free_row_mass(g) <= 0.8 + 1e-9
    band = g["band"]
    path = g["path"]
    adj = path == 10
    seen = set()
    for a, b in zip(g["pre"][adj], g["post"][adj]):
        ia = int(np.where(band.ravel() == int(a))[0][0])
        ib = int(np.where(band.ravel() == int(b))[0][0])
        ba, bb = divmod(ia, 4)[0], divmod(ib, 4)[0]
        ka, kb = divmod(ia, 4)[1], divmod(ib, 4)[1]
        assert abs(ba - bb) == 1
        assert ka == kb
        seen.add(tuple(sorted((ba, bb))))
    assert seen == {(i, i + 1) for i in range(7)}
