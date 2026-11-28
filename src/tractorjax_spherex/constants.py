"""Physical constants, unit factors, and FLAGS bit definitions for SPHEREx L2.

Lifted from the production driver (proj-spherex-gpupipe
analysis/test_optimizer_spherex_batch_tiled.py, L153-232). Tunable pipeline
defaults (tiling, background, solver) live in :mod:`tractorjax_spherex.config`;
this module holds only values that are fixed by the instrument / data format.
"""

from __future__ import annotations

import astropy.units as u

# SPHEREx native detector pixel scale.
SPHEREX_PIXSCALE = 6.15  # arcsec / native pixel
PIXAREA_CONST_SR = ((SPHEREX_PIXSCALE * u.arcsec) ** 2).to_value(u.sr)
ARCSEC2_TO_SR = (1.0 * u.arcsec**2).to_value(u.sr)

# Internal flux unit scaling: the L2 IMAGE is MJy/sr; multiplying by the
# per-pixel solid angle (sr) gives MJy/pixel, and IMG_SCALE converts that to
# mJy/pixel for numerical conditioning of the linear solve. Reported fluxes are
# in mJy.
IMG_SCALE = 1.0e9  # MJy -> mJy

# Bit definitions of the L2 FLAGS extension (SPHEREx Explanatory Supplement
# v2.0, Table 16). Bits 20 and 22-29 are set by pipeline 6.5 and later; older
# files leave them at zero.
FLAG_BITS = {
    "TRANSIENT": 0,
    "OVERFLOW": 1,
    "SUR_ERROR": 2,
    "PHANTOM": 4,
    "REFERENCE": 5,
    "NONFUNC": 6,
    "DICHROIC": 7,
    "MISSING_DATA": 9,
    "HOT": 10,
    "COLD": 11,
    "FULLSAMPLE": 12,
    "PHANMISS": 14,
    "NONLINEAR": 15,
    "PERSIST": 17,
    "OUTLIER": 19,
    "CROSSTALK": 20,
    "SOURCE": 21,
    "GHOST": 22,
    "GHOST_FPA": 23,
    "GHOST_EXT": 24,
    "STREAK": 25,
    "BLOOM": 26,
    "SNOWBALL": 27,
    "HALO": 28,
    "SATELLITE_HALO": 29,
}


def _bits(names):
    out = 0
    for name in names:
        out |= 1 << FLAG_BITS[name]
    return out


# The two mask lists follow the SPHEREx pipeline and the IRSA photometry tool
# (Explanatory Supplement v2.0, Sec. 3.3, "Flag usage").
#
# Flags that mark a pixel unusable for photometry (zeroed inverse variance).
# OUTLIER is deliberately not here: the L2 outlier module flags pixels about
# 2 sigma above their surroundings, only upward, and skips SOURCE pixels, which
# cover catalog sources brighter than about 19 AB. Masking it in the fit removes
# the upward fluctuations of every fainter source and biases its flux low (by
# up to ~20% for sources a little fainter than the SOURCE limit).
MASK_FLAGS = [
    "SUR_ERROR",
    "NONFUNC",
    "MISSING_DATA",
    "HOT",
    "COLD",
    "NONLINEAR",
    "PERSIST",
    "BLOOM",
    "SNOWBALL",
    "HALO",
    "SATELLITE_HALO",
]
MASKBITS = _bits(MASK_FLAGS)

# Flags excluded from the background estimate (on top of bad variance).
BKG_MASK_FLAGS = [
    "OVERFLOW",
    "SUR_ERROR",
    "NONFUNC",
    "MISSING_DATA",
    "HOT",
    "COLD",
    "NONLINEAR",
    "PERSIST",
    "OUTLIER",
    "SOURCE",
    "TRANSIENT",
    "BLOOM",
    "SNOWBALL",
    "HALO",
    "SATELLITE_HALO",
]
BKG_MASKBITS = _bits(BKG_MASK_FLAGS)

# Per-visit quality bits of the output column ``quality_flag`` (see
# tractorjax_spherex.quality): a row with any bit set is left out of spectra.
QUALITY_BITS = {
    # fit_chi2 above visit_chi2_rel_max x the source's median fit_chi2 in the run:
    # an unflagged bad pixel, a cosmic ray or unmodeled structure under the source
    "BAD_FIT": 0,
    # no unmasked pixel under the source's template (fit_chi2 undefined)
    "NO_DATA": 1,
}
QUALITY_BAD_FIT = 1 << QUALITY_BITS["BAD_FIT"]
QUALITY_NO_DATA = 1 << QUALITY_BITS["NO_DATA"]

# Pixels mapped to a known catalog source (part of BKG_MASKBITS; never masks the
# photometry).
SOURCE_BIT = 1 << FLAG_BITS["SOURCE"]

# Fixed batch-shape caps (F2 policy) — the A2537 full-depth field maxima with
# headroom. Padding every tile's flux vector to a fixed width lets the jitted
# solver compile once per run instead of once per distinct shape. Applied
# automatically only when fitting the full catalog (see PhotometryConfig).
MAX_PS_CAP = 112
MAX_GAL_CAP = 352
MAX_MOG_K_CAP = 9
