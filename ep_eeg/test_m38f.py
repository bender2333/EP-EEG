"""Math checks for the M38F preregistration. No EEG is synthesized here."""
import numpy as np

from ep_eeg.m38f import (
    BANDS_MU, EA_EPS, GAMMA_TARGET, N_SRC, PRE_SUBJECTS, TARGETS,
    apply_whiten, mean_covariance, prepare, whiten_matrix,
)
from ep_eeg.m20c import BANDS8
from ep_eeg.m35e import GAMMA


def test_mu_beta_edges_are_the_preregistered_eight():
    assert BANDS_MU == (
        (7.0, 11.0), (9.0, 13.0), (11.0, 15.0), (13.0, 17.0),
        (16.0, 20.0), (19.0, 23.0), (22.0, 26.0), (26.0, 32.0),
    )
    assert len(BANDS_MU) == 8
    assert all(4.0 < lo < hi <= 32.0 for lo, hi in BANDS_MU)
    assert BANDS_MU != BANDS8
    assert N_SRC == 128
    assert GAMMA == 0.05
    assert GAMMA_TARGET == 0.15


def test_pretrain_pool_excludes_targets_and_subject_88():
    assert 88 not in PRE_SUBJECTS
    assert set(TARGETS).isdisjoint(PRE_SUBJECTS)
    assert min(PRE_SUBJECTS) == 10 and max(PRE_SUBJECTS) == 109
    assert len(PRE_SUBJECTS) == 99


def test_alignment_uses_only_the_training_trials():
    rng = np.random.default_rng(0)
    train = rng.normal(size=(12, 5, 30))
    other = rng.normal(size=(12, 5, 30)) * 50.0
    cov, centered = mean_covariance(train)
    whiten = whiten_matrix(cov)
    scale = float(np.trace(cov) / cov.shape[0])
    ridge = cov + EA_EPS * scale * np.eye(cov.shape[0])
    got = whiten @ ridge @ whiten.T
    assert np.allclose(got, np.eye(cov.shape[0]), atol=1e-8)
    again, _ = mean_covariance(train)
    assert np.allclose(whiten_matrix(again), whiten)
    assert not np.allclose(whiten_matrix(mean_covariance(other)[0]), whiten)
    whitened = apply_whiten(centered, whiten)
    assert whitened.shape == train.shape


def test_volt_scale_alignment_stays_positive():
    rng = np.random.default_rng(1)
    train = 1e-5 * rng.normal(size=(20, 22, 80))
    cov, centered = mean_covariance(train)
    whiten = whiten_matrix(cov)
    scale = float(np.trace(cov) / cov.shape[0])
    ridge = cov + EA_EPS * scale * np.eye(cov.shape[0])
    got = whiten @ ridge @ whiten.T
    assert np.allclose(got, np.eye(cov.shape[0]), atol=1e-6)
    whitened = apply_whiten(centered, whiten)
    assert np.isfinite(whitened).all()


def test_split_lake_graph_is_certified():
    g = prepare(38000)
    from ep_eeg.m21e import certificate_now, symmetry_gap
    from ep_eeg.m36e import free_row_mass
    cert = certificate_now(g)
    assert cert["certified"]
    assert symmetry_gap(g) == 0.0
    assert free_row_mass(g) <= 0.80
    assert float(g["lr"].config.decay) == 1e-4
    assert g["ns"] == 128
