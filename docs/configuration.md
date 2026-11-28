# Configuration

Every option lives on {class}`tractorjax_spherex.config.PhotometryConfig`. The
defaults are the **configuration of record** of the SPHEREx deblending
campaign, so `PhotometryConfig()` with no arguments is the recommended setup:

| what | default | why |
|---|---|---|
| estimator | `solver="eigfloor"` | sign-free, calibrated errors, no faint-end bias ({doc}`solvers`) |
| catalog depth | `fit_zmag_max=21` | fit only sources brighter than z-band AB 21: at full Legacy Survey depth the solve is under-determined and the paired scatter on common sources is ~1.3× wider ({doc}`catalogs`) |
| background | `bkg_model="cwave+photutils"` | removes the He I 1.083 µm airglow stripe before the 2-D fit, on cutouts large enough to bin it ({doc}`backgrounds_systematics`) |
| tiling | `tile_size=15`, `tile_halo=3`, a free constant per tile | the geometry every calibration was measured on ({doc}`how_it_works`) |
| PSF | `psf_zone_interp=True`, `psf_core_shift="auto"` | zone-blended kernels, re-registered on their measured cores for the QR2 optical PSF (off costs 10–15 % on blends); the R7 effective PSF needs no shift |
| execution | `precision="fp32"`, `pad_bucket=32`, `prefetch="thread"` | the error calibration was established at fp32; the rest is throughput only |

Change `solver` (and read {doc}`solvers`) to select a different estimator, and
`fit_zmag_max=None` to fit the full catalog (the `eigfloor_prior` trade-off
arm). A real-data walk-through of these defaults on a crowded cluster field is
{doc}`cluster_example`.

```python
from tractorjax_spherex import PhotometryConfig
cfg = PhotometryConfig(device="cpu")           # defaults, on CPU
```

A config round-trips to YAML/TOML so a run is reproducible from one file:

```python
cfg.to_yaml("run.yaml")
cfg = PhotometryConfig.from_file("run.yaml")
```

On the CLI, `--config run.yaml` loads a file and any explicit flags override it.

## Fields

### Solver

| field | default | meaning |
|---|---|---|
| `solver` | `"eigfloor"` | `linear` / `eigfloor` / `eigfloor_prior` / `lasso` ({doc}`solvers`) |
| `eig_floor` | `1e-2` | relative eigenvalue floor (`eigfloor`, `eigfloor_prior`) |
| `lasso_alpha` | `"auto"` | LASSO penalty; `"auto"` = per-tile `sqrt(2 ln p)` |
| `lasso_n_iter` | `1000` | FISTA iterations (`lasso`) |
| `protect_zmag_max` | `20.0` | bright-source protection tier (`lasso`, `eigfloor_prior`) |
| `prior_sigma_frac` | `0.15` | `sigma_prior = frac * f_SED` (`eigfloor_prior`); plateau scan over 0.05–0.5 on WISE/IRAC anchors — bright-end fidelity saturates below ~0.15, photo-z insensitive throughout |
| `prior_sigma_min_ujy` | `5.0` | floor on `sigma_prior` [µJy] (`eigfloor_prior`) |

### Catalog depth

| field | default | meaning |
|---|---|---|
| `fit_zmag_max` | `21.0` | fit only sources brighter than this z-band AB mag (the configuration of record); `None` = full catalog. A catalog with no usable `flux_z` at all is fitted at its own depth, with a warning |

### Tiling / batching

| field | default | meaning |
|---|---|---|
| `tile_size` | `15` | core tile size (native px) |
| `tile_halo` | `3` | halo width for PSF wings (native px) |
| `pad_bucket` | `32` | round batch widths up to this multiple (throughput; replaces caps) |
| `tile_chunk` | `0` | solve tiles in fixed vmap chunks to bound GPU memory (`0` = one batch) |
| `max_ps_cap` / `max_gal_cap` / `max_mog_k_cap` | `None` | fixed batch widths; `None` = auto policy |

| `cap_auto_margin` | `1.1` | headroom multiplier on a measured (`"auto"`) cap |
| `strict` | `False` | abort on the first failing cutout instead of skipping it |

#### Sizing the caps

A cap is a *fixed* batch width, so the jitted solve compiles once per run
instead of once per distinct tile shape. **A tile that needs more slots than
the cap takes its whole cutout out of the product**: the pipeline logs the
failure, skips the cutout, and reports the total in one
`INCOMPLETE PRODUCT: N of M cutouts failed and were skipped` warning.

Three guards make that visible and avoidable:

- `max_ps_cap="auto"` (likewise `max_gal_cap`) measures the field's real
  densest-tile occupancy before the first solve and sizes the cap from it
  (times `cap_auto_margin`). The scan is pure geometry — catalog positions and
  `shape_r` through each cutout's WCS — so it costs one header parse per
  cutout, no pixels and no solve. Cutouts that a *manually* chosen cap would
  drop are listed in a warning up front, before the run spends time on them.
- An overflow raises {class}`~tractorjax_spherex.config.CapExceededError`,
  which carries the width that was actually needed and the ways to fix it.
- Every product records `complete`, `n_cutouts_attempted`, `n_cutouts_failed`
  and `failed_cutouts` in its parquet metadata, so a reader can tell a partial
  run from a full one without the log. `tractorjax-spherex run` exits **2** when the
  product is incomplete, and `strict=True` turns the first failure into an
  exception so a partial product is never written at all.

```python
# safest full-depth configuration: let the field decide the widths
PhotometryConfig(pad_bucket=0, max_ps_cap="auto", max_gal_cap="auto")
```

:::{warning}
The defaults (`MAX_PS_CAP = 112`, `MAX_GAL_CAP = 352`) were sized on one
sparse field (A2537) and do not generalize. Measured densest-tile occupancies
across eight real SPHEREx fields at `tile_size=15`, `tile_halo=3`:

| field | max point sources | max galaxies |
|---|---|---|
| A1361 | 51 | 110 |
| A2187 | 60 | 102 |
| SpARCS J1613+5649 | 62 | 101 |
| A2537 | 79 | 266 |
| A2055 | 80 | 139 |
| SPT-CL J0546-5345 | **128** | 242 |
| SPT-CL J2145-5644 | **192** | **373** |
| COSMOS | **268** | **450** |

Half the fields exceed a default, COSMOS by 2.4×. Keep the `pad_bucket=32`
default (it turns the caps off entirely), or use `"auto"` — never a hand-picked
constant carried over from another field.
:::

### Background

| field | default | meaning |
|---|---|---|
| `bkg_model` | `"cwave+photutils"` | `photutils` / `cwave+photutils` / `plane` / `none` ({doc}`backgrounds_systematics`) |
| `bkg_box_size` | `10` | `Background2D` box size |
| `bkg_filter_size` | `3` | `Background2D` filter size |
| `bkg_cwave_nbins` | `48` | wavelength bins for the airglow profile (`cwave+photutils`) |
| `bkg_cwave_min_per_bin` | `20` | minimum pixels per wavelength bin |

### Rendering

| field | default | meaning |
|---|---|---|
| `psf_sampling` | `0.2` | native-pixel size per PSF-stamp pixel (0.2 = 5× oversampled) |
| `psf_zone_interp` | `True` | blend the delivered zone kernels bilinearly at each tile center instead of rounding to one zone |
| `psf_core_shift` | `"auto"` | re-register each zone kernel's core onto its declared fiducial (`calib/psf_core_offsets.ecsv`, 726/726 cells) on QR2 optical-PSF cutouts; skipped on R7 effective-PSF cutouts. `True` forces it (and raises on an R7 cutout), `False` never shifts |
| `fixed_max_factor` | `5.0` | oversampled rendering factor |

There is no switch for the PSF *kind*: a bundle says whether it carries the QR2
optical cube or the R7 effective PSF (`PSFKIND`), and the pipeline renders each
accordingly (see *Data model*). A run may mix both; each kind compiles its own
solver once.

`psf_core_shift` needs `psf_zone_interp=True` on `backend="jax"` (the shifts are
applied as phase ramps on the zone basis); `backend="cpu-tractor"` shifts the
stamp directly and supports it standalone. Turning it off costs real flux
accuracy on blends — measured on one blended QSO, p90 13–15% per visit on both
backends — so leave it on unless you are reproducing a pre-0.2 product.

### Outputs

| field | default | meaning |
|---|---|---|
| `visit_diagnostics` | `"auto"` | per-visit fit quality: `"auto"` = on for `backend="jax"` with any solver but `lasso`; `True` insists (and raises elsewhere); `False` skips it |
| `visit_chi2_rel_max` | `10.0` | a visit whose `fit_chi2` exceeds this multiple of its source's median over the run gets `quality_flag` bit `BAD_FIT`; `None` = never |

With the diagnostics on every row also carries `fit_chi2`, `mask_frac` and
`quality_flag` ({doc}`data_model`), and
{func}`~tractorjax_spherex.spectra.build_spectra` leaves flagged visits out
(`drop_flagged=False` keeps them). They come from the design matrix the solve
already built (about 2% of the run time on a MIG 3g slice) and flag what a flux
error cannot: an unflagged bad pixel, a cosmic ray or unmodeled structure under
the source. The cut is relative to the source's own median because a bright
source's residuals grow with its flux, and it looks at the fit, never at the
spectrum's shape, so a real emission line is kept. On the 1,456 LSST DP1 QSOs
(about 400k visits) the default flags 0.5% of the visits and removes a third of
the >5σ channel spikes of the binned spectra. Switching the diagnostics on
changes XLA's fusion of the solve, so fluxes agree with an off run to rounding
(≤ 1e-4 σ), not to the bit; needs tractor-jax ≥ 0.3.1.

### Execution

| field | default | meaning |
|---|---|---|
| `backend` | `"jax"` | `jax` or `cpu-tractor` ({doc}`cpu_backend`) |
| `cpu_tiling` | `True` | `cpu-tractor`: solve tile by tile on the JAX backend's grid; `False` = one whole-cutout joint solve |
| `cpu_tile_background` | `True` | `cpu-tractor` tiled path: fit a free constant per tile, as the JAX backend always does (inert with `cpu_tiling=False`) |
| `device` | `"auto"` | `auto` / `gpu` / `cpu` (JAX backend) |
| `precision` | `"fp32"` | `fp32` or `fp64` |
| `prefetch` | `"thread"` | overlap CPU build with GPU solve (`thread`) or not (`sync`) |
| `gpu_mem_fraction` | `None` | `XLA_PYTHON_CLIENT_MEM_FRACTION` (e.g. `0.45` when sharing) |
| `gpu_preallocate` | `False` | if `False`, JAX grows memory on demand instead of grabbing ~75% |

## Validation

`PhotometryConfig` validates on construction and raises `ConfigError` for unknown
enums or the unsupported `cpu-tractor` + non-`linear` combination. See
{doc}`solvers` for the backend × solver matrix.
