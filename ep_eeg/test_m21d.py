"""M21D harness. Structural checks do not load a session."""
import ast
from pathlib import Path

import numpy as np

from ep_eeg import m20d as D
from ep_eeg.m21d import (
    ACC_FLOOR, ACC_PROMOTE, GAP_TARGET, N_PER, READ_BUDGET, WIDE, ARMS,
    build, n_lakes_of, owners_of, promotes,
)


def test_no_e_loader():
    path = Path(__file__).resolve().parent / "m21d.py"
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


def _read_edges(g):
    eff = np.asarray(g["lr"].brain.efficacy, float)
    m = g["path"] == D.PATHS["read"]
    return list(zip(g["pre"][m].tolist(), g["post"][m].tolist(), eff[m].tolist()))


def test_private_readout_is_one_partner_per_lake():
    for arm in ARMS:
        g = build(arm, 1)
        assert D.certificate(g)["certified"]
        assert D.free_mass(g) <= D.FREE_CAP + 1e-9
        n_lakes, n_per = g["n_lakes"], g["n_per"]
        assert n_per == N_PER[arm]
        assert n_lakes == n_lakes_of(arm)
        edges = _read_edges(g)
        pairs = {(min(a, b), max(a, b)) for a, b, _w in edges}
        assert len(pairs) == n_lakes * 4
        big, out = g["big"], g["out"]
        expected = {(int(big[lake, c]), int(out[c])) for lake in range(n_lakes) for c in range(4)}
        undirected = {tuple(sorted(p)) for p in expected}
        assert pairs == undirected
        mass = D.incoming(g, g["path"] == D.PATHS["read"])
        assert abs(float(mass.max()) - READ_BUDGET) < 1e-8
        # heavy side is the outlet: fan-in n_lakes against fan-in 1, same Lipschitz
        assert abs(float(mass[out].max()) - READ_BUDGET) < 1e-8
        connected = big[:, :4].ravel()
        assert abs(float(mass[connected].max()) - READ_BUDGET / n_lakes) < 1e-8
        if n_per > 4:
            quiet = big[:, 4:].ravel()
            assert float(mass[quiet].max()) == 0.0


def test_spatial_private_matches_m20d_until_the_readout():
    seed = 19
    old = D.build("spatial_hier", seed)
    new = build("spatial_hier_private", seed)

    def amap(g, skip_read):
        eff = np.asarray(g["lr"].brain.efficacy, float)
        out = {}
        for i, (a, b) in enumerate(zip(g["pre"], g["post"])):
            if skip_read and g["path"][i] == D.PATHS["read"]:
                continue
            out[(int(a), int(b))] = float(eff[i])
        return out

    a, b = amap(old, True), amap(new, True)
    assert a.keys() == b.keys()
    for key in a:
        assert a[key] == b[key]
    # the dense readout is not the private one
    assert len(_read_edges(old)) == 12 * 4 * 2
    assert len(_read_edges(new)) == 3 * 4 * 2


def test_widths_and_hybrid_cover_every_band_lead():
    assert WIDE == 16
    wide = build("band_hier_wide_private", 2)
    assert wide["small"].shape == (3, 16)
    assert wide["big"].shape == (3, 16)
    owners = owners_of("spatial_band_hybrid_private")
    assert owners.shape == (66,)
    assert set(owners.tolist()) == set(range(9))
    region = D.lake_of_channel()
    for band in range(3):
        for ch in range(22):
            assert owners[band * 22 + ch] == int(region[ch]) * 3 + band
    hybrid = build("spatial_band_hybrid_private", 3)
    assert hybrid["small"].shape == (9, 4)
    assert D.certificate(hybrid)["certified"]


def test_promotion_rule_is_the_preregistered_cut():
    assert promotes(ACC_PROMOTE, 1.0)
    assert not promotes(ACC_PROMOTE - 0.001, GAP_TARGET + 0.01)
    assert promotes(ACC_FLOOR, GAP_TARGET)
    assert not promotes(ACC_FLOOR - 0.01, 0.0)
    assert abs(ACC_PROMOTE - (0.5034722222222222 + 0.03)) < 1e-15
    assert abs(GAP_TARGET - (0.09027777777777778 / 2.0)) < 1e-15
