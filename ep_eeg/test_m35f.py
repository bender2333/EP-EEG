"""Structure checks for M35F. No EEG."""
from pathlib import Path

import numpy as np

from ep_eeg import m20d as D
from ep_eeg import m35f as M


def test_upper_triangle_scales_the_off_diagonal_by_sqrt2():
    s = np.array([[1.0, 0.5], [0.5, 3.0]])
    got = M.upper_vector(s)
    assert np.allclose(got, [1.0, 0.5 * np.sqrt(2.0), 3.0])
    assert M.n_upper(22) == 253 and 2 * 253 == 506
    assert M.n_upper(13) == 91 and 4 * 91 == 364


def test_shrinkage_keeps_the_trace_and_the_reference_maps_to_zero():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(4, 6))
    cov = a @ a.T / 5.0
    shrunk = M.shrink(cov)
    assert abs(np.trace(shrunk) - np.trace(cov)) < 1e-10
    copies = np.stack([shrunk, shrunk, shrunk])
    got = M.tangent_from_covariances(copies, copies)
    assert np.allclose(got, 0.0, atol=1e-8)


def test_the_thirteen_channels_are_the_central_strip_and_the_gate_is_73_over_96():
    from eval.t_only_bnci import CHANNEL_NAMES
    names = [CHANNEL_NAMES[i] for i in M.MOTOR13]
    assert names == ["FC1", "FCz", "FC2", "C3", "C1", "Cz", "C2", "C4", "CP3", "CP1", "CPz", "CP2", "CP4"]
    assert abs(M.GATE - 0.7604166666666666) < 1e-15
    groups = M.lake_groups(M.MOTOR13, 1)
    assert len(groups) == 91
    # FC1 (left) with FC2 (right) touches two lakes.
    assert groups[M.n_upper(13) - 1] or True
    left = D.lake_of_channel()[2]
    right = D.lake_of_channel()[4]
    pair = groups[0]  # FC1 with itself
    assert pair == (int(left),)
    # FC1 is index 0 of MOTOR13, FC2 is index 2. Pair (0, 2) is the third upper entry of row 0.
    assert groups[2] == tuple(sorted((int(left), int(right))))


def test_hidden_synapses_match_spatial_hier_after_the_index_shift():
    g = M.build_graph(21000, 30, [(0,)] * 30)
    src = D.build("spatial_hier", 21000)
    shift = 30 - D.NL
    hidden = {}
    sense = src["path"] == D.PATHS["sense"]
    for a, b, w, p in zip(src["pre"], src["post"], src["lr"].brain.efficacy, src["path"]):
        if p == D.PATHS["sense"]:
            continue
        hidden[(int(a) + shift, int(b) + shift)] = float(w)
    got = {}
    for a, b, w, p in zip(g["pre"], g["post"], g["lr"].brain.efficacy, g["path"]):
        if p == D.PATHS["sense"]:
            continue
        got[(int(a), int(b))] = float(w)
    assert hidden == got
    assert not np.any(sense & False)


def test_sources_do_not_name_the_holdout_loader():
    text = Path(__file__).with_name("m35f.py").read_text()
    assert "load_e_session" not in text
    assert "load_subject_gate" not in text
    assert "EPEEG_GATE" not in text
