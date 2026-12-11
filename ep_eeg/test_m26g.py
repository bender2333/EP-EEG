"""Structural checks for M26G. No training and no session E."""
import pathlib

import numpy as np

from ep_eeg.m26g import (
    ARM_WTA, DECAY, M21C, M25G, RHO_CAP, WTA_PATH, build, free_row_mass, others, u_pre,
)
from ep_eeg import m21e as E
from ep_eeg.m20d import PATHS


def test_published_totals():
    assert abs(float(np.mean([np.mean(M25G[s]) for s in (0, 1, 2)])) - 0.7091049382716049) < 1e-15
    assert abs(float(np.mean(list(M21C.values()))) - 0.6782407407407408) < 1e-15


def test_source_does_not_name_an_e_loader():
    text = pathlib.Path(__file__).with_name("m26g.py").read_text()
    assert "load_e_session" not in text
    assert "load_subject_gate" not in text
    assert "sessions=" not in text


def test_loso_excludes_the_target_and_matches_epochs():
    assert others(1) == [2, 3, 4, 5, 6, 7, 8, 9]
    assert 4 not in others(4)
    assert u_pre(12 * 100, 100) == 18000


def test_wta_on_the_split_graph_is_certified():
    g = build(1, 0)
    assert g["ns"] == 128
    assert g["lr"].config.decay == DECAY and g["lr"].config.centered
    assert free_row_mass(g) <= RHO_CAP + 1e-8
    assert E.symmetry_gap(g) == 0.0
    assert E.certificate_now(g).get("certified")
    small = np.asarray(g["small"], int)
    first = set(small[:, :2].ravel().tolist())
    second = set(small[:, 2:].ravel().tolist())
    eff = np.asarray(g["lr"].brain.efficacy, float)
    wta = 0
    block = np.zeros((12, 4))
    loc_b = {int(i): k for k, i in enumerate(np.asarray(g["big"]).ravel())}
    loc_o = {int(i): k for k, i in enumerate(g["out"])}
    seen = {}
    for p, q, w, path in zip(g["pre"], g["post"], eff, g["path"]):
        if int(path) == PATHS["sense"]:
            if int(p) < 64:
                assert int(q) in first
            else:
                assert int(q) in second
        if int(path) == WTA_PATH:
            wta += 1
            assert w < 0
            seen[(int(p), int(q))] = w
        if int(path) == PATHS["read"] and int(p) in loc_b and int(q) in loc_o:
            block[loc_b[int(p)], loc_o[int(q)]] = w
    assert wta == 12
    for (p, q), w in seen.items():
        assert seen[(q, p)] == w
    assert np.allclose(block.sum(0), 0.0)
    assert ARM_WTA.startswith("m26g_")
