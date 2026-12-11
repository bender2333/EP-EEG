"""Structural checks for M25G. No training and no session E."""
import pathlib

import numpy as np

from ep_eeg.m25g import (
    ARM_FULL, ARM_SEG, DECAY, M21C, M24G, M32E, M35E, phasic_of, prepare,
)
from ep_eeg import m21e as E
from ep_eeg.m20d import PATHS


def test_published_totals():
    assert abs(float(np.mean([np.mean(M24G[s]) for s in (0, 1, 2)])) - 0.6886574074074074) < 1e-15
    assert abs(float(np.mean(list(M35E.values()))) - 0.683641975308642) < 1e-15
    assert abs(float(np.mean(list(M21C.values()))) - 0.6782407407407408) < 1e-15
    assert abs(float(np.mean(list(M32E.values()))) - 0.6358024691358025) < 1e-15


def test_source_does_not_name_an_e_loader():
    text = pathlib.Path(__file__).with_name("m25g.py").read_text()
    assert "load_e_session" not in text
    assert "load_subject_gate" not in text
    assert "sessions=" not in text


def test_phasic_is_the_within_trial_difference():
    tonic = np.arange(24, dtype=float).reshape(2, 3, 4)
    got = phasic_of(tonic)
    assert np.all(got[:, 0] == 0)
    assert np.allclose(got[:, 1], tonic[:, 1] - tonic[:, 0])


def _sense(g):
    eff = np.asarray(g["lr"].brain.efficacy, float)
    return [(int(p), int(q)) for p, q, path in zip(g["pre"], g["post"], g["path"]) if int(path) == PATHS["sense"]]


def test_full_arm_is_112_sources_with_decay():
    g = prepare(1, 0, ARM_FULL)
    assert g["ns"] == 112
    assert g["lr"].config.decay == DECAY
    assert g["lr"].config.centered
    assert E.symmetry_gap(g) == 0.0
    assert E.certificate_now(g).get("certified")
    posts = {q for _, q in _sense(g)}
    assert posts == set(np.asarray(g["small"], int).ravel().tolist())


def test_segregated_arm_splits_tonic_and_phasic():
    g = prepare(1, 0, ARM_SEG)
    assert g["ns"] == 128
    assert g["lr"].config.decay == DECAY
    small = np.asarray(g["small"], int)
    first = set(small[:, :2].ravel().tolist())
    second = set(small[:, 2:].ravel().tolist())
    tonic_posts, phasic_posts = set(), set()
    for src, dst in _sense(g):
        if src < 64:
            tonic_posts.add(dst)
            assert dst in first
        else:
            phasic_posts.add(dst)
            assert dst in second
    assert tonic_posts == first
    assert phasic_posts == second
    assert E.symmetry_gap(g) == 0.0
    assert E.certificate_now(g).get("certified")
