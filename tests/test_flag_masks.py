"""The fit and background masks follow the SPHEREx pipeline and the IRSA photometry
tool (Explanatory Supplement v2.0, Sec. 3.3, "Flag usage")."""

import numpy as np
import pytest

from fixtures.synth import make_synth_cutout
from tractorjax_spherex.background import build_background_mask
from tractorjax_spherex.config import PhotometryConfig
from tractorjax_spherex.constants import (
    BKG_MASK_FLAGS,
    BKG_MASKBITS,
    FLAG_BITS,
    MASK_FLAGS,
    MASKBITS,
)
from tractorjax_spherex.io.cutouts import read_cutout
from tractorjax_spherex.prepare import prepare_pixels

PIPELINE_FIT = {
    "SUR_ERROR", "NONFUNC", "MISSING_DATA", "HOT", "COLD", "NONLINEAR", "PERSIST",
    "BLOOM", "SNOWBALL", "HALO", "SATELLITE_HALO",
}  # fmt: skip
PIPELINE_BKG = PIPELINE_FIT | {"OVERFLOW", "OUTLIER", "SOURCE", "TRANSIENT"}


def test_lists_match_the_pipeline():
    assert set(MASK_FLAGS) == PIPELINE_FIT
    assert set(BKG_MASK_FLAGS) == PIPELINE_BKG
    assert MASKBITS == sum(1 << FLAG_BITS[n] for n in PIPELINE_FIT)
    assert BKG_MASKBITS == sum(1 << FLAG_BITS[n] for n in PIPELINE_BKG)


def test_bit_positions_of_the_newer_flags():
    # Explanatory Supplement v2.0, Table 16
    expected = {"OUTLIER": 19, "CROSSTALK": 20, "SOURCE": 21, "GHOST": 22, "GHOST_FPA": 23,
                "GHOST_EXT": 24, "STREAK": 25, "BLOOM": 26, "SNOWBALL": 27, "HALO": 28,
                "SATELLITE_HALO": 29}  # fmt: skip
    assert {n: FLAG_BITS[n] for n in expected} == expected


@pytest.mark.parametrize("name", ["OUTLIER", "SOURCE", "TRANSIENT", "OVERFLOW"])
def test_outlier_and_friends_do_not_mask_the_fit(name):
    # OUTLIER is a one-sided ~2 sigma clip that skips SOURCE pixels; masking it
    # in the fit biases sources fainter than the SOURCE limit low.
    assert not MASKBITS & (1 << FLAG_BITS[name])
    assert BKG_MASKBITS & (1 << FLAG_BITS[name])


def test_fit_flags_are_background_flags_too():
    assert MASKBITS & ~BKG_MASKBITS == 0


@pytest.mark.parametrize(
    "name", ["OUTLIER", "SOURCE", "TRANSIENT", "PHANMISS", "HALO", "NONLINEAR", "HOT"]
)
def test_prepare_pixels_zeroes_only_fit_flags(tmp_path, name):
    path = tmp_path / "cut.fits"
    make_synth_cutout(
        path, nx=20, ny=20, sources=[{"x": 10.0, "y": 10.0, "flux_mjy": 1.0}]
    )
    cut = read_cutout(path)
    flags = np.array(cut.flags, copy=True)
    flags[10, 10] |= 1 << FLAG_BITS[name]
    cut.flags = flags
    prep = prepare_pixels(cut, PhotometryConfig(bkg_model="none"))
    assert (prep.invvar[10, 10] == 0) == (name in PIPELINE_FIT)
    assert prep.invvar[10, 11] > 0


@pytest.mark.parametrize("name", ["OUTLIER", "TRANSIENT", "OVERFLOW", "SOURCE", "HALO"])
def test_background_mask_excludes_pipeline_background_flags(name):
    flg = np.zeros((3, 3), dtype=">i4")
    var = np.ones((3, 3))
    flg[1, 1] = 1 << FLAG_BITS[name]
    mask = build_background_mask(flg, var)
    assert mask[1, 1] and not mask[0, 0]
