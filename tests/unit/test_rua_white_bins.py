"""Use evidence from both colored rows to disambiguate visible receiving pads."""

import numpy as np
import pytest

from alpha_gym.data_engine.harness.adapters.kitchen_packing import BINS, _white_bins

COLORS = {
    tag: np.array([x, y, 0.279])
    for y, tags in ((0.02, ("red", "green", "blue")), (0.13, ("purple", "cyan", "yellow")))
    for x, tag in zip((0.27, 0.38, 0.49), tags, strict=True)
}
PADS = [np.array([x, 0.245, 0.279]) for x in (0.27, 0.38, 0.49)]


def test_extra_white_counter_patch_is_never_returned_as_a_pad():
    decoy = np.array([0.415, -0.29, 0.279])
    actual = _white_bins(COLORS, [PADS[1], decoy, PADS[2], PADS[0]])
    np.testing.assert_equal([actual[k] for k in BINS], PADS)


@pytest.mark.parametrize("observed", [[], PADS[:2], [*PADS, PADS[1] + [0.01, 0, 0]], [*PADS[:2], PADS[0]]])
def test_missing_or_ambiguous_cluster_is_not_filled_by_geometry(observed):
    with pytest.raises(ValueError, match="ambiguous_station_white"):
        _white_bins(COLORS, observed)


def test_bad_colored_row_cannot_authorize_a_transfer():
    with pytest.raises(ValueError, match="invalid_station_spacing"):
        _white_bins(dict(COLORS, yellow=COLORS["red"]), PADS)
