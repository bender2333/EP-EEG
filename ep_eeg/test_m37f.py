"""Structure checks for M37F. No EEG."""
from eval.preprocess import _SOS, band_sos
from ep_eeg.m37f import BANDS10, N_SRC, ARM1, ARM2


def test_the_default_filter_is_still_4_to_35_hz():
    assert band_sos((4.0, 35.0)) is _SOS
    wide = band_sos((4.0, 48.0))
    assert wide is not _SOS
    assert wide.shape == _SOS.shape


def test_ten_bands_make_160_sources_and_eight_make_128():
    assert len(BANDS10) == 10
    assert BANDS10[0] == (4.0, 8.0) and BANDS10[-1] == (40.0, 44.0)
    assert N_SRC[ARM1] == 160 and N_SRC[ARM2] == 128
