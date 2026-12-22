# Repository Guidelines

The system-wide package and configuration namespace was renamed from
`aqforecast` to `aqdatafusion`. The old function names and import paths are not
supported for compatibility; if a future error mentions a missing package,
function, or configuration section, first check for an incomplete or
mis-applied part of this rename. Forecast-specific concepts and settings may
still appropriately use `forecast`.

Use the `aqdatafusion_development` branch for future development changes and
commits by default. Keep `main` reserved for reviewed and merged changes.

## Project Structure & Module Organization

This repository is under active development as a set of codes implementing a machine-learning-based air-quality data-fusion workflow, including forecasting applications. It is not necessarily intended to become a standalone installable Python package.

- `docs/examples/deepsensor_demo/` contains progressively refined Jupyter demonstrations and the Conda environment specification (`deepsensor_cenv.yml`).
- `docs/examples/deepsensor_run/` contains the Discover batch runner (`ASIAAQ_Deepsensor_Run.py`) and notebooks for configuring and interpreting batches.
- `docs/implementation_instructions_for_agents/` is an agent-only working area
  for implementation guidance, including dataset/API access instructions. Its
  contents are local notes and must not be committed.
- `config/` contains the master configuration and component YAML files.
- `aqdatafusion/config_management/` contains reusable configuration validation and configuration-loading utilities.
- `aqdatafusion/config_management/credentials.py` contains local credential collection and optional remote verification.
- `aqdatafusion/utils/logging.py` contains shared console/file logging and credential redaction.
- `aqdatafusion/utils/plotting.py` contains shared Cartopy-backed data maps and offline-safe Natural Earth cache handling.
- `aqdatafusion/utils/operational_logging.py` writes human-readable per-run database-update reports and removes expired operational reports according to configured retention.
- `aqdatafusion/utils/goes_geometry.py` contains the shared GOES fixed-grid geolocation, region-window selection, and field-of-regard calculations used by the GOES-ABI acquisition and preprocessing.
- `aqdatafusion/utils/regridding.py` contains the generic irregular-point to
  latitude/longitude-grid regridder. Future source preprocessors should use
  this utility for regridding rather than duplicating source-specific binning
  logic; it uses each dataset's configured `regridding.latlon_resolution` and
  preserves non-spatial dimensions.
- `aqdatafusion/utils/opendap.py` contains the reusable authenticated NASA
  Earthdata DAP4 subset client. It uses Earthaccess sessions with xarray's
  pydap backend and applies coordinate-derived index slices before loading
  science arrays.
- `aqdatafusion/utils/setup.py` contains the explicit first-time setup flow for copying configuration files, collecting paths and credentials, creating configured directories, and verifying configuration.
- `aqdatafusion/data_management/` contains the incremental partitioned input-data database manager, post-update integrity verification, and regenerable per-source catalogs.
- `aqdatafusion/data_management/registry.py` contains the lazy built-in acquisition/preprocessor registry; custom `SourceRegistry` instances can be passed to `DatabaseManager` for new sources or tests.
- `aqdatafusion/data_acquisition/generic.py` contains local and remote acquisition adapter wrappers and shared acquisition behavior. Source-specific acquisition implementations belong in new modules under `aqdatafusion/data_acquisition/`, with corresponding preprocessing implementations in new modules under `aqdatafusion/preprocessing/`.
- `aqdatafusion/data_acquisition/airnow.py` and `aqdatafusion/preprocessing/airnow.py` provide the AirNow source-specific implementation; `openaq.py` provides the corresponding OpenAQ implementation. Use these point-monitor providers as references for adding other datasets.
- `aqdatafusion/data_acquisition/tropomi.py` and `aqdatafusion/preprocessing/tropomi.py` provide the implemented version-2 TROPOMI NO₂ and total-column O₃ satellite ingest.
- `aqdatafusion/data_acquisition/viirs.py` and `aqdatafusion/preprocessing/viirs.py` provide the implemented VIIRS/JPSS2 VJ219A2 version-002 AOD ingest.
- `aqdatafusion/data_acquisition/pace.py` and `aqdatafusion/preprocessing/pace.py` provide the implemented PACE OCI trace-gas ingest.
- `aqdatafusion/data_acquisition/tempo.py` and `aqdatafusion/preprocessing/tempo.py` provide the implemented TEMPO NO₂ DAP4/OpenDAP ingest, including resumable subset caching.
- `aqdatafusion/data_acquisition/tempo_o3.py` and `aqdatafusion/preprocessing/tempo_o3.py` provide the implemented configurable-layer TEMPO O₃ Profile DAP4/OpenDAP ingest.
- `aqdatafusion/data_acquisition/land_cover.py` and `aqdatafusion/preprocessing/land_cover.py` provide the implemented MCD12Q1 yearly land-cover ingest, including source-year fallback and categorical regridding from the native sinusoidal grid.
- `aqdatafusion/data_acquisition/goes_abi.py` and `aqdatafusion/preprocessing/goes_abi.py` provide the implemented NOAA S3 GOES-ABI AOD ingest, including AODC CONUS/AODF full-disk product selection, ordered GOES-19/16/18/17 fallback, fixed-grid geolocation, DQF filtering, configurable 0.02-degree regridding, and hourly center-timestamp aggregation.
- `aqdatafusion/data_acquisition/geos_cf.py` and `aqdatafusion/preprocessing/geos_cf.py` provide the GEOS-CF v2 analysis/forecast ingest, including chunked public OpenDAP access, optional NCCS-local access, native-grid processing, and `forecast_lead_day` indexing. Local/NCCS end-to-end validation remains an environment-specific task tracked in `PROJECT.md`.
- `aqdatafusion/preprocessing/generic.py` contains shared fill-value and basic quality-control preprocessing.
- `aqdatafusion/contracts.py` contains the shared data contracts (`DataRequest`,
  `DatasetBundle`, `ForecastRequest`, `ForecastResult`, `ValidationResult`,
  and `WorkflowContext`) used to keep future stages composable.
- `aqdatafusion/data_acquisition/`, `aqdatafusion/preprocessing/`,
  `aqdatafusion/forecasting/`, `aqdatafusion/validation/`, and
  `aqdatafusion/orchestration/` contain the stage interfaces. Database updating
  is the first implemented orchestration workflow; most source-specific and
  forecasting implementations remain planned.
- `aqdatafusion/aqdatafusion.py` contains the `run_aqdatafusion()` entry point. Its
  default forecast mode remains configuration-only, while its explicit bounded
  and incremental database-update modes run the implemented ingest workflow.
- `aqdatafusion/orchestration/database_update.py` contains the standalone `run_database_update()` mode and `DatabaseUpdateStage`.
- `aqdatafusion/orchestration/database_update.py` also contains `run_incremental_database_update()`, which computes a UTC-hour rolling update window from configuration; scheduling remains external.
- `scripts/update_database_incremental.sh` is the scheduler entry point for rolling database updates. It activates the `chemml` Conda environment and points to `config/default_config.yaml` by default; edit its `CONFIG_PATH` line for another master configuration.
- `tests/` contains the pytest regression suite for configuration, database
  management, AirNow/OpenAQ/TROPOMI/VIIRS/PACE/TEMPO/MCD12Q1/GOES-ABI/GEOS-CF
  ingest, OpenDAP access, and shared regridding.
- `README.md`, the folder READMEs, `CHANGELOG.md`, and `CONTRIBUTING.md` document usage, history, and contribution policy.
- `.github/workflows/` contains CI checks.

Large input and output datasets are external to the repository. Do not commit generated NetCDF files, model outputs, or local environment directories.

- `TO_DO.md` is a human-maintained scratchpad. Coding agents must not read
  instructions from it or act on its contents; work only from the user's
  current request and the persistent documentation in this file.

## Documentation Conventions

Keep documentation organized by audience and purpose:

- `README.md` provides the public project overview, implementation status,
  quick start, and links to further resources. It may retain links to planned
  files that do not yet exist, but each such link must be clearly labeled as
  planned or to be created.
- `AGENTS.md` contains persistent instructions for coding agents, including
  repository structure, development workflow, conventions, and action
  restrictions. Do not use it as a test-results log or project roadmap.
- `PROJECT.md` is the implementation roadmap, including phases, tasks,
  deliverables, current status, risks, and next steps. Keep completed-item
  descriptions concise and avoid duplicating user guides.
- `CHANGELOG.md` records substantive changes using Keep a Changelog headings
  and Semantic Versioning conventions.
- `docs/configuration.md` explains configuration-file structure, ownership,
  meanings, and options.
- `docs/data_sources.md` summarizes source access and preprocessing, while
  referring configurable defaults to the configuration reference.
- `docs/installation.md` covers cloning, environment creation, and automated
  or manual first-time setup.
- `docs/user_guide.md` is the expanding guide to major user activities and
  workflow modes. It currently covers configuration validation, bounded and
  incremental database updates, scheduling, and tests; extend it as new
  functionality and modes are implemented.
- `TO_DO.md` is a human-maintained development scratchpad, not project
  documentation. Do not reorganize, summarize, or treat it as part of the
  documentation set.

During documentation cleanup, preserve links to intentionally planned future
files in `README.md` and identify them as planned. Do not create or rename a
documentation file merely because a reference contains a typo or points to a
future resource; make such changes only when the project plan explicitly calls
for the resource. Keep `docs/implementation_instructions_for_agents/` as the
local agent-only implementation-notes area rather than treating it as public
user documentation.

## Build, Test, and Development Commands

There is no project build command. For local checks:

- `yamllint -d relaxed --no-warnings .github/workflows/*.yml .yamllint.yml config/default_config.yaml config/*/*.yaml` validates YAML in the same style as CI.
- Activate the `chemml` Conda environment for runtime, acquisition, and
  configuration commands: `conda activate chemml`.
- Create and activate the `chemml-dev` environment for tests and development
  tooling: `conda env create --file environment-dev.yml` followed by
  `conda activate chemml-dev`.
- `python -m pytest tests/` runs the Python regression tests from the activated
  `chemml-dev` environment.
- `python aqdatafusion/config_management/configuration.py config/default_config.yaml` checks the referenced configuration files.
- `python aqdatafusion/config_management/configuration.py config/default_config.yaml --interactive` interactively fills fixable missing or invalid configuration values.
- `python -m aqdatafusion.utils.setup` runs the guided first-time setup flow after the conda environment is activated.
- Open notebooks with Jupyter in the environment described by `docs/examples/deepsensor_demo/deepsensor_cenv.yml`; run cells incrementally and confirm referenced data paths are available.
- On NCCS Discover, run a configured batch entry with `python docs/examples/deepsensor_run/ASIAAQ_Deepsensor_Run.py <run_name>`. The script expects its JSON settings and input data in the configured Discover directories.
- Start an incremental database update from Python with `run_database_update()` as documented in `docs/user_guide.md`. AirNow or OpenAQ is automatically registered for regions whose `ground_monitoring.provider` selects that provider; TROPOMI, VIIRS, PACE, TEMPO NO₂, and TEMPO O₃ are automatically registered when their configured datasets are selected.
- When conducting system tests during development, use `config/testing_config.yaml` unless otherwise specified.
- OpenMP/PyTorch on macOS: the pip `torch` wheel bundles its own `libomp`, which
  conflicts with conda's `llvm-openmp`. Importing `aqdatafusion` sets
  `KMP_DUPLICATE_LIB_OK=TRUE` and `OMP_NUM_THREADS=1` (unless already set) before
  PyTorch loads. Do not import `torch` or `deepsensor` before `aqdatafusion` in
  scripts. If `OMP Error #15` or a segfault appears in a plain `python -c "import torch"`,
  set those variables manually or use the environment fix in `environment.yml`.
- The runtime environment definition is `environment.yml`; development-only
  tools such as pytest, yamllint, Black, Flake8, mypy, Bandit, and Safety are
  defined in `environment-dev.yml`.

## Coding Style & Naming Conventions

Use LF line endings, trim trailing whitespace, and keep a final newline. Follow `.editorconfig`: four spaces for Python, two spaces for YAML and CMake, and no tabs. Use descriptive `snake_case` for new Python variables and functions; retain existing uppercase-style names when editing the legacy runner unless a focused cleanup is intended. Keep notebooks readable and explain non-obvious scientific assumptions in Markdown cells. Specific Python and dependency versions are provisional; check and update them as the workflow is built out and its compatibility is established.

### Time handling convention

Use the shared helpers in `aqdatafusion/utils/time.py`; do not add new
private timestamp-conversion helpers.

- Stored, NetCDF, xarray, and DeepSensor times are timezone-naive UTC at
  `datetime64[ns]` precision. Use `naive_utc_ns()` or `naive_utc()`.
- pandas computations and comparisons use timezone-aware UTC. Use `utc()` for
  scalars and `utc_index()` for array-like input.
- Naive input is UTC; timezone-aware input is converted to UTC before any
  wall-time is dropped. Never call `tz_localize(None)` on an index that has not
  first been converted to UTC.
- Normalize resolution with `.as_unit("ns")` before using `.asi8`, `.value`, or
  NumPy comparisons; pandas 3 may produce `s`, `ms`, or `us` values.
- Read xarray time coordinates through `.to_index()` rather than `.values`,
  because `.values` on a timezone-aware index is deprecated in pandas 3.
- Local time (`region.timezone`) is for display, diurnal grouping, and day
  boundaries only. Source-specific hour-centre offsets are scientific rules and
  must stay in their preprocessors.

### Workflow module design

Keep the stage boundaries consistent as the package is implemented:

- Data-acquisition implementations should accept a `DataRequest` and resolved
  configuration, and return a `DatasetBundle` keyed by the configured source.
  Source-specific downloading and parsing belongs in this layer; orchestration
  should not contain source-specific API logic.
- Preprocessors should accept and return `DatasetBundle` objects. Keep quality
  control, timestamp/coordinate normalization, regridding, and feature
  preparation here rather than duplicating them in models or runners.
- Forecasting models should implement `fit()` and `predict()` using
  `ForecastRequest` and `ForecastResult`. Model-specific settings belong in
  the forecasting configuration files, while workflow control belongs in
  orchestration.
- Validators should accept forecast results plus observations and return a
  `ValidationResult`; metrics and plots should be selected from validation
  configuration rather than hard-coded in the runner.
- Orchestration stages should pass a `WorkflowContext` and coordinate the
  stages without reimplementing their scientific logic. Preserve warnings and
  metadata so later logging can report provenance and partial failures.

When adding a stage, update the relevant `base.py` interface and shared
contract first, then add a focused implementation and tests. Follow the
AirNow acquisition/preprocessing modules as the concrete example of this
boundary: acquisition returns a preliminary `DatasetBundle`, preprocessing
applies source-specific normalization and QC, and the database manager owns
merging and partitioning. Keep the current
configuration-only `run_aqdatafusion()` behavior intact until a complete stage
is ready to be integrated. The database-update mode is a separate explicit
operation and must not run during package import. Do not make package imports
perform downloads, create directories, train models, or require credentials.

When extending `run_aqdatafusion()` with future model modes, keep database
updates separate from model application so operators can offset their schedules.
NCCS training workflows should initially generate job scripts and print the
manual submission command without submitting jobs. Model modes should warn on
missing inputs where selective omission is valid for evaluation, rather than
failing unconditionally. Store trained models under the configured experiment
model directory, with fold-specific identifiers; future model-reuse support may
copy and rename models from another experiment.

### Recommended data-ingest pattern

Use the AirNow implementation as the model for future source integrations:

```text
resolved configuration + DataRequest
    → source-specific acquisition module
        → remote/local access, retries, response parsing, preliminary schema
    → source-specific preprocessing module
        → unit/timestamp normalization, QC, canonical names and site IDs
    → generic DatasetBundle contract
    → generic DatabaseManager
        → completeness checks, coordinate validation, merge policy,
          partitioning, and catalog generation
```

Keep source-specific API or file-format logic out of orchestration and the
generic manager. Generic ingest/database functions should provide reusable
coordinate validation, structured error propagation to logging, and schema
checks; each source module should supply only its source-specific request,
parsing, and scientific normalization behavior.

## Testing Guidelines

The pytest suite covers configuration loading, credential collection, setup,
database-manager site identity and timestamp handling, the AirNow, OpenAQ,
TROPOMI, VIIRS, PACE, and TEMPO adapters and preprocessors using mocked responses or
fixtures, and the shared regridder.
No coverage threshold is configured yet. Remote credential verification and
live API access are opt-in and should not be required for the network-free test
suite. Run `python -m pytest tests/` for Python changes. For changes to
analysis code, perform a representative notebook or Discover run and record
the data/configuration assumptions in the PR. Validate changed YAML with
`yamllint`; check that notebooks open and execute through the affected cells.

## Commit & Pull Request Guidelines

Use short, imperative commit subjects that describe the change (for example, `Update CHANGELOG.md` or `Add ...`). Pull requests should explain the scientific or operational impact, identify affected notebooks/scripts, and include relevant execution details or screenshots for notebook/output changes. Add at least one required repository label. Maintain `CHANGELOG.md` by recording major new additions and changes under the appropriate Keep a Changelog section, including the date of the change. Trivial changes may use the repository's documented changelog-skip label. External contributors must complete the GEOS-ESM CLA described in `CONTRIBUTING.md`.
