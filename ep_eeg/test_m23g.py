"""Structural checks for the M23G readout. No training and no session E."""
import pathlib

import numpy as np

from ep_eeg.m23g import (
    ARM_CSP, ARM_DUAL, M20C, M22G, M28E, M31E, M32E, RHO_CAP,
    free_row_mass, paley_read_signs, prepare,
)
from ep_eeg.m20d import PATHS
from ep_eeg import m21e as E


def test_published_vectors_match_the_prereg_means():
    assert abs(np.mean(list(M32E.values())) - 0.6358024691358025) < 1e-15
    assert abs(np.mean(list(M20C.values())) - 0.6369598765432098) < 1e-15
    assert abs(np.mean(list(M22G.values())) - 0.625) < 1e-15
    assert abs(np.mean(list(M31E.values())) - 0.6126543209876544) < 1e-15
    assert abs(np.mean(list(M28E.values())) - 0.5825617283950618) < 1e-12


def test_source_does_not_name_an_e_loader():
    text = pathlib.Path(__file__).with_name("m23g.py").read_text()
    assert "sessions=" not in text
    assert "BNCI2014" not in text
    assert "get_data" not in text


def test_paley_columns_are_balanced():
    signs = paley_read_signs()
    assert signs.shape == (12, 4)
    assert np.allclose(signs.sum(axis=0), 0.0)
    assert np.allclose(signs.T @ signs, 12 * np.eye(4))


def _assert_wta(g):
    eff = np.asarray(g["lr"].brain.efficacy, float)
    pre, post, path = g["pre"], g["post"], g["path"]
    out = set(int(i) for i in g["out"])
    wta = path == 6
    assert wta.sum() == 12
    assert np.all(eff[wta] < 0)
    seen = {}
    for p, q, w, m in zip(pre, post, eff, wta):
        if not m:
            continue
        seen[(int(p), int(q))] = w
        assert int(p) in out and int(q) in out
    for (p, q), w in seen.items():
        assert seen[(q, p)] == w
    read = path == PATHS["read"]
    block = np.zeros((12, 4))
    loc_b = {int(i): k for k, i in enumerate(g["big"].ravel())}
    loc_o = {int(i): k for k, i in enumerate(g["out"])}
    for p, q, w, m in zip(pre, post, eff, read):
        if m and int(p) in loc_b and int(q) in loc_o:
            block[loc_b[int(p)], loc_o[int(q)]] = w
    assert np.allclose(block.sum(axis=0), 0.0)
    assert E.symmetry_gap(g) == 0.0
    assert E.certificate_now(g).get("certified")
    assert free_row_mass(g) <= RHO_CAP + 1e-8


def test_dual_graph_is_308_sources_with_negative_outlets():
    g = prepare(1, 0, ARM_DUAL)
    assert g["ns"] == 308
    assert g["alpha"] == np.exp(-0.5)
    _assert_wta(g)


def test_csp_graph_is_32_sources_with_the_same_readout():
    g = prepare(1, 0, ARM_CSP)
    assert g["ns"] == 32
    _assert_wta(g)
