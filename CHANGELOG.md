# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.0.0/), and releases follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Forecast grid application can return posterior samples
  (`sample_posterior`, `n_samples`, `seed`). Samples are drawn from the model
  over the full grid and written as `{variable}_sample_{i}`, matching the
  retrospective output. DeepSensor's forecast `Prediction` table cannot store
  these predictions for multi-variable targets (DeepSensor 0.4.4), so the
  workaround bypasses it. Regression tests cover shape, seeding, sample
  statistics, and variable assembly (2026-12-22).

- Shared time-handling helpers in `aqdatafusion/utils/time.py` define one UTC
  convention: naive UTC at `datetime64[ns]` for storage and xarray/DeepSensor
  data, and timezone-aware UTC for pandas computation. Regression tests cover
  mixed offsets and input resolutions (2026-12-22).

### Changed

- Duplicated private UTC conversion helpers across the data-management,
  conditioning, acquisition, and orchestration modules now use the shared
  time utilities, and xarray time coordinates are read with `.to_index()`
  rather than the deprecated tz-aware `.values` (2026-12-22).

- `docs/examples/02_model_training.ipynb` has separate Retrospective and
  Forecast sections, a retrospective point map of the model mean and standard
  deviation, and a forecast walkthrough for 1, 6, and 40 h leads (2026-12-18).
- Regression tests for NaN-masked evaluation targets and for `plot_data_map`
  region-bound defaults and point placement (2026-12-18).

### Fixed

- Retrospective model evaluation writes observed monitor rows. Testing targets
  with missing pollutant values are filled before DeepSensor and the original
  mask is re-applied, so rows are no longer dropped when no site reports every
  pollutant at once (2026-12-18).
- `plot_data_map` applies the configured region bounds to plain axes and no
  longer passes `transform=None` to scatter plots, which drew point maps in
  display coordinates and left them blank (2026-12-18).
- Package import sets `KMP_DUPLICATE_LIB_OK=TRUE` and `OMP_NUM_THREADS=1`
  (unless already set) before PyTorch loads, avoiding the duplicate-OpenMP abort
  (`OMP Error #15`) and segfaults caused by the pip `torch` wheel's bundled
  `libomp` alongside conda's `llvm-openmp` (2026-12-18).

- Lead-specific forecast training builds task loaders for the requested
  `lead_times_hours` instead of the configured default list, so leads outside
  the configured list (for example 40 h) can be trained (2026-12-18).

### Changed

- GOES-ABI acquisition selects the `ABI-L2-AODF` full-disk product when the
  region lies outside the `ABI-L2-AODC` CONUS-sector footprint (2026-12-10).
  Previously, regions such as SCL (Santiago) returned no GOES-ABI data.
- GOES-ABI acquisition transfers only the region's pixels, using HDF5
  byte-range reads, and the preprocessor geolocates only the region window
  (2026-12-10). A full-disk granule for SCL shrinks from about 43 MB to about
  0.06 MB.
- GOES-ABI acquisition warns when the region lies outside the GOES field of
  regard for all configured satellites, or only partly inside it (2026-12-10).

### Added (dependencies)

- `h5py` and `h5netcdf` for partial reads of remote GOES granules (2026-12-10).

### Added

- SINAICA hourly ground-monitor acquisition with live station discovery,
  validated-first crude fallback, and explicit OpenAQ-aligned stream/pollutant
  timestamp rules for Valle de Mexico (2026-12-11). Other networks are reported
  and skipped until their timestamp mappings are calibrated.
- Retrospective `model_evaluation` mode with multi-pollutant prediction output,
  optional posterior samples, GEOS-CF and nearest-monitor baselines, and
  fold-specific validation files.
- Retrospective `model_application` mode for hourly gridded NetCDF predictions
  from a saved fold model, including mean, standard deviation, and optional
  posterior samples.
- Cross-fold retrospective `model_validation` mode with pollutant-specific
  baseline metrics, fold aggregation, local-time performance plots,
  monitor-level Taylor diagrams, and confidence-interval coverage.
- Retrospective DeepSensor TaskLoader construction and a lazy ConvNP wrapper
  with configurable stride-based training and best-model checkpointing.
- `run_aqdatafusion(mode="model_training")` for interval-based retrospective
  conditioning, cross-validation splitting, and one-fold ConvNP training.
- Incremental partitioned input-data database management with per-source
  catalogs and integrity verification.
- AirNow, OpenAQ, VIIRS, TROPOMI, PACE, TEMPO NO₂/O₃ Profiles, MCD12Q1,
  GOES-ABI, and developed GEOS-CF acquisition/preprocessing paths.
- Authenticated NASA Earthdata DAP4/OpenDAP access through xarray and pydap,
  including resumable TEMPO subset caching and chunked GEOS-CF access.
- Rolling database-update mode with configurable lookback, lookahead, and
  maximum-window safeguards.
- Human-readable per-run database-update reports with configurable retention.
- Per-source wall-time measurements in database-update reports.
- Adapter registry supporting lazy built-in registration, custom registries,
  and explicit adapter overrides.
- `scripts/update_database_incremental.sh` for Conda-based cron or NCCS
  scheduler integration.
- Configuration management, credential handling, shared regridding, and
  network-free regression and integration fixtures.
- A database-acquisition example notebook, public database reading, and shared
  offline-safe Cartopy plotting with first-time Natural Earth layer caching.

### Changed

- Rolling database updates accept per-input overrides of the lookback,
  lookahead, and maximum-window settings through
  `aqdatafusion.inputs.<source>.incremental_update`. VIIRS uses a 21-day
  lookback and a 14-day publication latency.
- Rolling-window look-ahead is now zero by default and is set per input.
  Only GEOS-CF, a forecast, overrides it to five days, so observation sources
  no longer request future timestamps.
- Database updates request only the contiguous runs of missing timestamps
  instead of the whole interval, so existing data are not downloaded again.
- Sources with `publication_latency_days` record unavailable timestamps in
  `.acquisition_attempts.json` and stop re-requesting them once an attempt
  has been made at least that many days after the timestamp.
- `run_aqdatafusion()` now supports explicit and rolling database-update modes.
- Source-specific adapter registration moved from `DatabaseManager` into a
  reusable registry.
- Database updates now keep partitions from older filename/grid families out of
  active merges, retain them with warnings, and allow configured GEOS-CF
  missing variables to be reported as availability warnings.
- Point-monitor merges now normalize site IDs and let newer records replace
  older records with the same site ID and timestamp.
- Documentation was organized by audience across the README, agent guidance,
  roadmap, configuration reference, data-source reference, installation guide,
  and user guide.

### Fixed

- TEMPO grid normalization snaps the target grid's lower edge to the native
  lattice. Region bounds that are not whole multiples of the cell size, such as
  MEX latitude 18.5 at 0.04 degrees, previously placed every target center half
  a cell from the native centers and discarded all TEMPO O₃ rows.
- Database catalogs and integrity scans skip `.ipynb_checkpoints` and
  `*-checkpoint*` autosave copies, as well as `.tmp` staging files, so editor
  copies are no longer reported as unmatched partitions.
- VIIRS preprocessing retains days for which granules were returned but
  quality control removed every pixel, storing them as NaN timestamps rather
  than dropping them and implying the data were unpublished.
- DeepSensor DataProcessor wrapper: region bounds are mapped with equal
  latitude/longitude spans, saved processors reload through DeepSensor's native
  folder loader, and extra gridded dimensions such as GEOS-CF
  `forecast_lead_day` are expanded into separate variables instead of being
  silently dropped.
- DeepSensor TaskLoader wrapper: removed zero-filling of missing evaluation
  targets, report only context sources actually used, pass a configurable
  `deepsensor.task_loader.time_freq` (default hourly), and unnormalise
  passthrough variables without normalisation parameters.
- Timestamp normalization, monthly/yearly partition boundaries, leap-year
  handling, duplicate merging, coordinate consistency, and catalog validation.
- Operational cleanup now removes only expired per-run reports and preserves
  the general application log.

### Removed

### Deprecated

## Versioning notes

No public release has been cut yet. Future release entries should use a
version heading such as `## [0.1.0] - YYYY-MM-DD` and move the corresponding
items out of `Unreleased`.
