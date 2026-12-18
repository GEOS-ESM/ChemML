# ChemML Project Development Plan

**Repository**: <https://github.com/GEOS-ESM/ChemML.git>

**Default development branch**: `aqdatafusion_development`

## Project Overview

ChemML is a high-resolution air-quality data-fusion system that combines satellite observations, numerical model outputs, and ground-based measurements using deep learning. Forecasting is one application; the system is also intended to support retrospective assessment and other analyses of PM2.5, O₃, and NO₂ at fine spatial resolution (for example, 1 km) over user-defined regions.

### Project Goals

1. **Primary goal**: Develop an operational air-quality data-fusion system using machine learning, with forecasting as one application.
2. **Secondary goals**:
   - Integrate multiple NASA Earth observation datasets.
   - Provide uncertainty quantification through ensemble forecasting.
   - Enable both retrospective analysis and real-time forecasting.
   - Deploy on NASA NCCS infrastructure.
   - Support scientific research and operational applications.

### Target Capabilities

- **Spatial resolution**: 1 km
- **Forecast horizon**: 72 hours, with an option for up to 120 hours
- **Update frequency**: Daily
- **Pollutants**: PM2.5, O₃, and NO₂
- **Uncertainty**: 90% confidence intervals
- **Validation**: Comprehensive metrics with cross-validation

### `run_aqdatafusion` Workflow Modes

`run_aqdatafusion()` is the planned high-level entry point for the major
operating modes of the data-fusion system. Modes should remain explicit so
database maintenance, model development, evaluation, and model application
can be scheduled or repeated independently.

Implemented modes:

- `database_update`: update the configured input-data databases for a specified
  half-open time interval and region. Optional source selection allows focused
  acquisition or testing.
- `incremental_database_update`: update a configuration-defined rolling
  interval, such as the previous day. This mode is intended for an external
  scheduler such as cron; the scheduler invokes the mode but remains separate
  from the workflow implementation.
- `model_training`: condition a specified retrospective interval, apply an
  optional spatial/temporal cross-validation split, and train one ConvNP fold.
- `forecast_training`: create causal lead-specific TaskLoaders and train one
  ConvNP model per configured forecast lead.
- `model_forecasting`: apply saved lead-specific models at forecast
  initialization times and write gridded NetCDF forecasts.

Planned modes:

- `model_evaluation`: load a trained CNP and apply it at designated target
  locations over a specified interval, producing predictions and comparison
  statistics where held-out observations are available.
- `training_and_evaluation_pipeline`: partition input data in space and time
  according to a configured cross-validation strategy, generate per-fold
  training job scripts, apply each trained fold model to its validation fold,
  calculate performance statistics, and aggregate results across folds. The
  initial implementation should generate scripts and print the NCCS command
  needed to run them, but must not submit or start jobs automatically.
- `model_application`: load a trained CNP and produce a spatially and
  temporally complete gridded output over a designated domain and interval.
  This differs from `model_evaluation`, which targets selected locations for
  comparison with observations.
- `incremental_model_application`: run `model_application` for an interval
  defined relative to the current time, such as a daily forecast of the next
  several days. It is intended for scheduled use after the required input data
  are available.

Database updates and model-application modes are separate operations and may be
offset in time. A model mode encountering missing input data should normally
issue a warning and continue where possible, since deliberately withheld
inputs may be part of evaluation or testing. Missing data should become an
error only when the requested model or configuration requires a complete input
that cannot be produced.

GEOS-CF lead handling remains retrospective-only in the current Phase 3
conditioning workflow: `forecast_lead_day=0` is selected for retrospective
conditioning. During forecast development, forecast mode must select or retain
the appropriate GEOS-CF forecast lead based on the requested forecast lead
time; it must not inherit the retrospective analysis-lead selection blindly.

Trained models belong under the configured experiment model directory and
should be named using the experiment name plus a unique cross-validation-fold
identifier when applicable. Future configuration should allow an experiment
to reference a model trained by another experiment. Setup for that option may
copy the source experiment's model files into the new experiment's model
directory and rename them for the new run; this reuse workflow is planned but
not yet implemented. A future configuration setting is also needed for the
directory where generated NCCS job scripts are written.

## Development Phases

### Phase 1: Foundation — Complete

**Objective**: Establish project infrastructure and core utilities.

**Tasks**:

- [x] Define project structure.
- [x] Create configuration system design.
- [x] Set up GitHub repository and branch.
- [x] Define package structure and interfaces.
  - [x] Add the configuration-management package.
  - [x] Add shared utility modules, including logging.
  - [x] Add data-acquisition interfaces and package scaffold.
  - [x] Add preprocessing interfaces and package scaffold.
  - [x] Add forecasting-model interfaces and package scaffold.
  - [x] Add validation interfaces and package scaffold.
  - [x] Add workflow-orchestration interfaces and package scaffold.
- [x] Define configuration file layout and ownership.
- [x] Implement configuration validation/checking utility.
- [x] Implement a runtime loader that resolves and merges component configurations.
- [x] Integrate configuration loading and checking with the new forecasting runner.
- [x] Create `config/credentials/credentials_template.yaml`.
- [x] Create `config/filepaths/filepaths_template.yaml`.
- [x] Create `config/regions/region_template.yaml`.
- [x] Implement credentials management and optional remote verification.
- [x] Set up logging utilities.
- [x] Create database manager framework with partitioned storage, completeness checks, incremental merging, and catalog regeneration.
- [x] Implement a startup/install function that guides users through creating configuration files, entering credentials, creating configured directories, and verifying the setup.
- [x] Write initial configuration documentation.
- [x] Add an initial configuration regression test.
- [x] Create the initial AQ-data-fusion runner skeleton that loads configuration and returns run status.
- [x] Add credential-management tests.

**Deliverables**:

- ~~Package skeleton with all directories and shared stage interfaces.~~
- ~~Configuration file templates.~~
- ~~Credentials management system.~~
- ~~Basic logging infrastructure.~~
- ~~Database manager with incremental update support.~~
- ~~A startup/install function for first-time configuration and credential setup.~~
- ~~First draft of the Installation Guide.~~
- ~~First draft of the Configuration Reference.~~
- ~~First draft of the User Guide.~~

**Current status**:

The Phase 1 foundation is complete. Configuration loading and validation,
credential management, setup utilities, shared contracts, database management,
and the initial workflow interfaces are available. Forecasting, validation, and
DeepSensor workflow execution remain future phases.

### Phase 2: Data Acquisition — Complete

**Objective**: Acquire, quality-control, standardize, and maintain local
databases for all configured input sources.

**Tasks**:

- [x] Implement data acquisition and preprocessing for AirNow, OpenAQ,
  VIIRS, GOES-ABI, TROPOMI, PACE, TEMPO NO₂, TEMPO O₃ Profiles, and MCD12Q1
  land cover, including database integration and source-specific regression
  coverage.
- [x] Validate GEOS-CF remote OpenDAP database updates.
- [x] Add SINAICA hourly automatic-monitor ingest with validated/crude
  reconciliation and OpenAQ-aligned timestamps for Valle de Mexico. Validate
  a two-week MEX database update and exact last-week OpenAQ overlap; other
  networks' timestamp calibration and quality-flag interpretation remain open.
- [x] Complete GEOS-CF local NCCS and end-to-end database-update validation.
- [x] Common data acquisition functionality, including integrity verification,
  coordinate checks, shared regridding, structured acquisition errors, empty
  source handling, registry-based adapters, operational reports, and regression
  fixtures/tests.
- [x] Update and streamline project documentation, including deployment and
  workflow guidance.
- [x] Integrate database-update and incremental-update modes with
  `run_aqdatafusion()`, including the Conda scheduler entry point and rolling
  window safeguards.
- [x] Examples and scripting/orchestration, including
  `scripts/update_database_incremental.sh`, the data-acquisition notebook, and
  the shared Cartopy plotting function with local caching and offline fallback.
- [x] Testing and verification
  - [x] Conduct an end-to-end database-update test covering acquisition,
    preprocessing, merging, partition writing, and catalog generation.
  - [x] Conduct an all-up database-update test covering every implemented dataset over a period
    that crosses a month boundary. Verify multi-source downloads, database
    merging, monthly partitioning, catalogs, and subsequent data access.
  - [x] Test data acquisition on NCCS. Schedule ongoing data ingest:
    - [x] Create scripts to update the database in NCCS on a regular (daily) cadence.
    - [x] Schedule scripts to run automatically using `cron`.
    - [x] Verify that data are being ingested as intended.

**Deliverables**:

- ~~Functional data acquisition modules for the immediate Phase 2 sources.~~
- ~~Data quality control procedures.~~
- ~~Download scripts for historical data.~~
- ~~Unit tests for data modules.~~
- ~~Network-free adapter tests with mocked API/filesystem responses.~~
- ~~Representative raw-data and standardized database fixtures.~~
- ~~Tests for partial updates, retry/failure behavior, and remaining-gap
  reporting.~~
- ~~Automated database updating script.~~
- ~~Database integrity verification.~~
- ~~Documentation for data sources.~~

**Dependencies**:

- Phase 1 completion.
- NASA Earthdata credentials.
- AirNow and OpenAQ API keys.
- NCCS access.

### Phase 3: Data Conditioning — Complete

**Objective**: Convert the standardized acquired databases into
DeepSensor-compatible data structures, construct derived features, align
source timestamps, and apply DeepSensor normalization for model development
and application.

**Tasks**:

- [x] Define a reusable Phase 3 conditioning API that returns a dictionary of
  source-keyed pandas DataFrames and xarray Datasets, preserving the native
  representation needed by each source and DeepSensor.
- [x] Extend database loading beyond `read_database()` to support:
  - [x] Loading all available data by default.
  - [x] Absolute half-open time windows with configurable start and end
    timestamps.
  - [x] Relative windows defined by independently configurable lookback and
    lookahead durations from the current UTC time or an explicit reference
    timestamp.
  - [x] Optional ground-monitor filtering by stable `site_id` values supplied
    by a future cross-validation-chunk function.
- [x] Implement deterministic spatial cross-validation by requested training
  site count or fraction, with balanced test-site reuse across folds and
  complete site test coverage.
- [x] Convert loaded source data into DeepSensor-compatible structures while
  retaining source, variable, coordinate, and provenance metadata.
- [x] Apply the explicit source-specific variable prefixes defined in
  `input_data_config.yaml` without changing the archived database schema.
- [x] Implement generic constructed-feature utilities for rolling, resampled,
  grouped, and time-of-day aggregations. Keep feature definitions in memory
  and recreate them from the local database as needed rather than archiving
  them.
- [x] Add dataset-specific feature-engineering implementations, including
  retrospective centered-window features and forecasting-safe prior-window
  features such as centered-weekly-average and prior-weekly-average. GEOS-CF
  AOD and wind-speed features and UTC satellite calendar/weekly features are
  implemented in the conditioning workflow.
- [x] Implement common-time alignment supporting both:
  - [x] Retrospective alignment, which may use centered or otherwise
    non-causal windows when the full time interval is available.
  - [x] Forecasting-safe alignment, which only uses data available at or before
    the requested timestamp.
  - [x] Exact, nearest-with-tolerance, and alias/reindexed views for daily,
    hourly, irregular, and constructed features.
  - [x] Validation that aligned timestamps are indexable by DeepSensor and are
    evenly spaced when used as sequential samples.
- [x] Implement DeepSensor `DataProcessor` management using one processor per
  experiment, fitted only on the training data. Support loading an existing
  processor and saving a newly fitted processor under the experiment model
  directory.
- [x] Support one processor per cross-validation fold when an experiment uses
  spatial or temporal cross-validation, preventing validation data from
  influencing normalization statistics.
- [x] Synchronize `deepsensor_config.yaml` and
  `aqdatafusion_config.yaml` with the supported coordinate, alignment,
  feature, and normalization settings.
- [x] Add a reusable retrospective conditioning entry point that keeps
  conditioned data in memory for immediate use, recreates it from the local
  input databases and saved processor, and supports lazy loading and bounded
  materialization where practical. Conditioned data must not be persisted at
  this stage; full-workflow NCCS batch scripting is deferred until model
  training, testing, and evaluation are implemented.
- [x] Add regression tests for loading subsets, relative windows, site
  filtering, source prefixes, constructed features, both alignment modes,
  evenly spaced timestamps, processor reuse, and fold-specific processors.
- [x] Document the conditioning API, feature semantics, timestamp leakage
  rules, processor lifecycle, and DeepSensor handoff.

**Deliverables**:

- Flexible source-loading and filtering API built on the local partitioned
  databases.
- DeepSensor-compatible source-keyed data-conditioning modules.
- Explicit source-prefixed variables and preserved provenance metadata.
- Generic and dataset-specific constructed-feature framework, including
  centered retrospective and prior forecasting-safe features.
- Common-time alignment and timestamp-aliasing/reindexing workflow with
  causal and non-causal modes.
- Experiment- and cross-validation-fold-specific DeepSensor processors.
- Reusable in-memory retrospective conditioning entry point and workflow
  documentation.
- Unit and integration tests.
- Phase 3 user and developer documentation.

**Dependencies**:

- Phase 2 completion.
- Sample data from all sources.

Phase 3 is complete. The reusable in-memory conditioning workflow, source
feature engineering, alignment modes, training/fold-specific processors,
regression tests, and documentation are implemented. Full-workflow batch
optimization remains deferred to the later model workflow phases.

### Phase 4: Retrospective Data-Fusion Model and Forecasting — Implemented

**Objective**: Implement DeepSensor-based retrospective data-fusion and
forecasting workflows. Retrospective mode trains, evaluates, and applies
models over historical intervals, while forecasting mode constructs causal
lead-specific tasks and applies one model per forecast lead.

**Tasks**:

- [x] Build retrospective DeepSensor `TaskLoader` inputs from conditioned
  data, including linked multi-pollutant monitor context and UTC auxiliary
  time features.
- [x] Create a DeepSensor wrapper for ConvNP for retrospective model training
  and application.
- [x] Implement the retrospective training pipeline.
- [x] Implement retrospective spatial and temporal cross-validation.
- [x] Create the retrospective data-fusion model workflow.
- [x] Implement retrospective inference and historical model application,
  including fold-specific prediction CSV output and reusable GEOS-CF and
  nearest-monitor baselines.
- [x] Add retrospective gridded model application with hourly NetCDF output
  and optional posterior samples.
- [x] Integrate retrospective model-training and model-evaluation stages with
  `run_aqdatafusion()`; cross-fold metric aggregation remains part of Phase 5.
- [x] Implement cross-fold retrospective validation metrics, baseline
  comparisons, local-time RMSE plots, monitor-level Taylor diagrams, and
  confidence-interval coverage reporting.
- [x] Implement GEOS-CF lead-time selection. The DataProcessor wrapper expands
  `forecast_lead_day` into separate context variables
  (`GEOS-CF_<var>_forecast_lead_day_<n>`), so all lead days currently reach the
  TaskLoader. Retrospective mode must use only lead 0 (analysis); forecasting
  mode must use the lead times required by the forecast model. Select leads in
  `build_task_loaders` and the application loader before TaskLoader
  construction, driven by workflow mode and configuration, and verify that
  retrospective training and application no longer receive leads 1–5.
- [x] Extend the validated retrospective workflow to operational forecasting,
  including forecast-specific input handling.
- [x] Add configurable forecasting settings, including `n_latest`, source-
  specific delta-t rules, lead-specific model directories, GEOS-CF lead-day
  selection, and prediction output organization.
- [x] Add reproducible ATL forecasting and retrospective smoke-test scripts.
  The tests trained 10-epoch ConvNP models and produced task summaries,
  training/validation loss plots, and gridded NetCDF predictions over a
  five-day December 2026 interval using the available ATL sources.
- [x] Verify that retrospective mode uses only GEOS-CF model lead day 0 and
  that forecast mode retains the appropriate model lead for each forecast
  lead time.
- [x] Remove redundant `_t0` suffixes from retrospective DeepSensor variable
  metadata while retaining zero-valued task offsets.
- [x] Normalize supported gridded inputs whose spatial dimensions arrive as
  `(time, lon, lat)` to the canonical `(time, lat, lon)` order.
- [x] Update `config/deepsensor/deepsensor_config.yaml` with the implemented
  ConvNP, processor, TaskLoader, and training settings.
- [x] Keep `config/aqdatafusion/aqdatafusion_config.yaml` current with the
  implemented retrospective workflow and feature settings.
- [x] Evaluate retrospective testing targets with partial pollutant coverage.
  DeepSensor drops every row with any missing target value, which removed all
  evaluation rows when no site reported every pollutant at once. Missing
  values are now filled, the testing loader is bound to the model, and only
  observed monitor values are written to the prediction CSV.
- [x] Default `plot_data_map` to the configured region bounds on plain axes as
  well as cartopy axes, and fix point maps that were drawn in display
  coordinates and appeared blank.
- [x] Add OpenMP runtime configuration for macOS PyTorch environments, avoiding
  duplicate-runtime aborts and segfaults.
- [ ] Optimize retrospective GPU training on NCCS.
- [ ] Create retrospective model-training scripts.
- [ ] Develop a model-versioning system.
- [ ] Conduct more extensive retrospective and forecasting tests across
  regions, lead times, source-availability patterns, and cross-validation
  configurations.
- [ ] Review and update the user/developer documentation and example
  notebooks for both retrospective and forecasting workflows. Progress:
  `docs/examples/02_model_training.ipynb` now has separate retrospective and
  forecast sections; the planned retrospective and real-time forecast
  notebooks remain to be created.

Forecast-specific validation baselines remain deferred: GEOS-CF evaluation
will select the appropriate lead-day index, nearest-monitor evaluation will
use the most recent measurement at or before the forecast zero hour, and a
monitor same-time-of-day training baseline may be added.

**Deliverables**:

- Retrospective TaskLoader construction layer.
- DeepSensor wrapper module for retrospective data fusion.
- Retrospective training pipeline with spatial and temporal cross-validation.
- Historical inference and model-application workflow.
- Lead-specific forecasting training and application workflow.
- Causal forecast TaskLoader construction with configurable source offsets.
- Cross-fold retrospective validation with pollutant-specific metrics,
  baseline comparisons, local-time RMSE plots, upper-right Taylor diagrams,
  and confidence-interval coverage plots.
- Retrospective training scripts for NCCS.
- Model checkpointing and versioning.
- Unit tests.
- Forecasting and retrospective documentation and example notebooks.

**Dependencies**:

- Phase 3 completion.
- Preprocessed training data.
- NCCS GPU access for retrospective training.

### Phase 5: Validation — Planned

**Objective**: Implement a comprehensive validation framework.

**Tasks**:

- [ ] Implement core metrics: bias, RMSE, and correlation.
- [ ] Create a stratification framework:
  - [ ] By monitoring site.
  - [ ] By forecast lead time.
  - [ ] By hour of day.
  - [ ] By region.
- [ ] Implement confidence-interval coverage analysis.
- [ ] Create sensitivity analysis for data outages.
- [ ] Keep `config/validation/validation_config.yaml` up to date as the validation system and its supported analyses are developed.
- [ ] Implement visualization tools.
- [ ] Create a validation reporting system.
- [ ] Develop validation scripts.

**Deliverables**:

- Validation metrics module.
- Stratification framework.
- Sensitivity analysis tools.
- Visualization functions.
- Automated reporting system.
- Validation scripts.
- Unit tests.
- Documentation.

**Dependencies**:

- Phase 4 completion.
- Forecast outputs.
- Ground-truth data.

### Phase 6: Orchestration — Planned

**Objective**: Implement workflow orchestration for operations.

**Tasks**:

- [ ] Create a retrospective-mode workflow.
- [ ] Implement a real-time-mode workflow.
- [ ] Develop a scheduling system for daily updates.
- [ ] Create an NCCS batch script for the complete retrospective workflow:
  conditioning, fold-specific model training, testing, evaluation, and result
  output. The script should be generated for manual user submission rather
  than submitted automatically. Use the resource defaults in
  `docs/examples/deepsensor_run/Deepsensor_Batch_Setup.ipynb` and generate a
  Slurm submission script for NCCS.
- [ ] Optimize the complete workflow for NCCS memory, storage, and repeated
  cross-validation use after representative end-to-end runs are available.
- [ ] Implement automated validation of previous forecasts.
- [ ] Set up monitoring and alerting.
- [ ] Create operational documentation.
- [ ] Test end-to-end workflows.

**Deliverables**:

- Retrospective workflow implementation.
- Real-time workflow with scheduling.
- NCCS deployment scripts.
- Automated validation workflow.
- Monitoring system.
- Operational documentation.
- Integration tests.

**Dependencies**:

- Phases 1–5 completion.
- NCCS production environment setup.

### Phase 7: Documentation and Testing — Planned

**Objective**: Complete documentation and comprehensive testing.

**Tasks**:

- [x] Create `docs/installation.md`.
- [x] Create `docs/user_guide.md`.
- [x] Create `docs/configuration.md`.
- [x] Create and maintain `docs/data_sources.md` as the canonical data-source reference.
- [ ] Create `docs/nccs_deployment.md`.
- [ ] Create `docs/api_reference.md`.
- [ ] Develop example Jupyter notebooks.
- [x] Create `docs/examples/01_data_acquisition.ipynb`.
- [x] Create `docs/examples/02_model_training.ipynb`.
- [ ] Create `docs/examples/03_retrospective_forecast.ipynb`.
- [ ] Create `docs/examples/04_realtime_forecast.ipynb`.
- [ ] Create `docs/examples/05_validation_analysis.ipynb`.
- [x] Set up the initial pytest test structure.
- [ ] Complete unit-test coverage.
- [x] Add database-manager regression and integration tests using representative CSV and NetCDF fixtures.
- [ ] Perform integration testing.
- [ ] Conduct a security review.
- [ ] Create tutorial videos and materials.
- [ ] Prepare for the initial release.

**Deliverables**:

- Complete documentation suite.
- Example notebooks for all workflows.
- Full test coverage.
- Security audit report.
- NCCS deployment guide.
- Tutorial materials.
- Version 0.1.0 release.

**Dependencies**:

- Phases 1–6 completion.

## Deferred Dataset Work

These datasets are outside the main implementation path and will be resumed
when their data availability and integration requirements are ready:

- [ ] GEMS ingest and preprocessing.
- [ ] GCAS ingest and preprocessing.
- [ ] TEMPO PM2.5 ingest and preprocessing — deferred until April 2027 because
  the product is not expected to be available before then.
- [ ] VIIRS aerosol-optical-depth ingest for additional satellite products,
  including VNP19A2 and VJ119A2, alongside the current VJ219A2 implementation.

## Current Development Status

Completed implementation areas are recorded in `CHANGELOG.md`. In summary,
the configuration foundation and the Phase 2 database-ingestion infrastructure
are implemented, including source registration, integrity verification,
incremental updates, operational reports, scheduler integration, and NCCS
validation. Phase 2 data acquisition is complete: the implemented source
adapters and GEOS-CF access modes have been validated, and scheduled
incremental database updates are operating as planned.

### In Progress

- 🚧 Expanded retrospective and forecasting validation, NCCS optimization,
  and workflow documentation/notebook updates.

### Upcoming

- DeepSensor conditioning validation in the NCCS environment.
- Complete-workflow NCCS memory, storage, and repeated cross-validation
  optimization.
- Full retrospective conditioning/training/testing/evaluation workflow and its
  manually submitted NCCS batch script.
- Additional workflow example notebooks.

## Technical Decisions

### Architecture Decisions

1. **Database organization**: Monthly NetCDF or CSV files organized by region and data source.
   - **Rationale**: Balances file size, access speed, and incremental updates.
2. **Machine-learning framework**: DeepSensor with a ConvNP architecture.
   - **Rationale**: Designed for spatiotemporal data fusion with uncertainty quantification.
3. **Spatial resolution**: 1 km grid.
   - **Rationale**: Balances computational cost with urban-scale resolution needs.
4. **Forecast horizon**: 72 hours, with a 120-hour option.
   - **Rationale**: Matches GEOS-CF availability and operational needs.

### Technology Stack

- **Language**: Python 3.9+
- **Core libraries**: NumPy, pandas, xarray, and PyTorch
- **Data access**: earthaccess
- **Ground-data access**: AirNow API through `requests`
- **ML framework**: DeepSensor
- **Developer tools**: pytest, yamllint, Black, and Flake8
- **Deployment**: NASA NCCS (Discover/ADAPT)
- **Version control**: Git (GitHub)

## Resource Requirements

### Storage (NCCS)

- Historical data: approximately 500 GB per region per year.
- Model weights: approximately 1 GB per trained model.
- Forecast outputs: approximately 10 GB per region per month.
- **Total estimated**: 1–2 TB per region.

### Compute (NCCS)

- **Training**: One GPU node, 24 hours per model.
- **Daily forecasting**: One CPU node, 2 hours per region.
- **Data processing**: One CPU node, 4 hours per day.

## Risk Assessment

### Technical Risks

| Risk | Probability | Impact | Mitigation |
| --- | --- | --- | --- |
| Data availability issues | Medium | High | Implement fallback data sources and robust error handling. |
| Model performance below expectations | Medium | High | Use extensive validation, ensemble methods, and iterative improvement. |
| NCCS resource constraints | Low | Medium | Optimize code and request adequate allocation. |
| DeepSensor integration challenges | Medium | Medium | Prototype early and use community support. |

### Operational Risks

| Risk | Probability | Impact | Mitigation |
| --- | --- | --- | --- |
| API rate limits | Medium | Medium | Implement caching and request optimization. |
| Data latency issues | Medium | Medium | Monitor data availability and adjust schedules. |
| Credential management | Low | High | Use secure storage, documentation, and backup procedures. |

## Success Metrics

### Technical Metrics

- **Forecast accuracy**: RMSE less than 20% of the observed range.
- **Forecast bias**: MNB less than 10%.
- **Forecast correlation**: R² greater than 0.75, with spatial and temporal correlation each above 0.6.
- **Spatial coverage**: More than 90% of monitoring sites.
- **Temporal coverage**: More than 95% of forecast periods.
- **Confidence calibration**: 90% confidence-interval coverage between 85% and 95%.

### Operational Metrics

- **Update frequency**: Daily forecasts without interruption.
- **Latency**: Forecasts available within 6 hours of data availability.
- **Reliability**: More than 99% uptime for automated workflows.

### Development Metrics

- **Code coverage**: More than 80% unit-test coverage.
- **Documentation**: 100% of public APIs documented.
- **Security**: Zero critical vulnerabilities.

## Communication Plan

### Documentation

- **Code**: Inline comments and docstrings.
- **API**: Auto-generated from docstrings.
- **User**: Markdown documentation in `docs/`.
- **Project**: This file (`PROJECT.md`).

## Version History

| Version | Date | Description |
| --- | --- | --- |
| 0.0.1-dev | November 2026 | Initial development version |
