# ChemML User Guide

ChemML is under active development. Configuration validation, bounded and
incremental input-data database updates, operational reports, and scheduler
support are available. AirNow, OpenAQ, SINAICA, TROPOMI, VIIRS, PACE, TEMPO, MCD12Q1,
and GOES-ABI acquisition and preprocessing paths are implemented; GEOS-CF
ingestion is developed. See [PROJECT.md](../PROJECT.md) for
implementation-testing status. Model training, forecasting,
and result evaluation remain under development.

## Validate a configuration

Run the configuration checker before a run:

```bash
python aqdatafusion/config_management/configuration.py config/default_config.yaml
```

Checking mode reports structural errors and warnings without modifying files.
Missing credentials and nonexistent configured paths are warnings unless
credentials are explicitly required.

Interactive mode prompts for fixable missing or invalid values:

```bash
python aqdatafusion/config_management/configuration.py \
    config/default_config.yaml --interactive
```

If credentials are needed, collect them separately with
`manage_credentials()` as described in the configuration reference. Credential
verification is optional and remote verification requires internet access.

## Run the current AQ-data-fusion skeleton

The runner is exposed as `run_aqdatafusion()`:

```python
from aqdatafusion import run_aqdatafusion

result = run_aqdatafusion("config/default_config.yaml")
print(result["status"])
print(result["message"])
```

When a run needs credentials, request credential collection and verification:

```python
result = run_aqdatafusion(
    "config/default_config.yaml",
    require_credentials=True,
)
```

This prompts for missing required credentials, performs the configured remote
checks, reloads the configuration with credentials required, and returns
`credentials_checked` or `credentials_failed`.

Use `require_credentials=False` for runs that do not need credential-dependent
data. Missing credentials then remain warnings rather than stopping the run.

The implemented database-update mode is also available through the same
runner:

```python
result = run_aqdatafusion(
    "config/default_config.yaml",
    mode="database_update",
    start_time="2026-08-04T00:00:00Z",
    end_time="2026-08-08T00:00:00Z",
    source_keys=["ground_monitors"],
    require_credentials=True,
)
print(result["report"])
```

To update the configured rolling window around the current UTC hour, use the
incremental mode. It does not require explicit start or end times:

```python
result = run_aqdatafusion(
    "config/default_config.yaml",
    mode="incremental_database_update",
    source_keys=["GEOS-CF", "ground_monitors"],
    require_credentials=True,
)
print(result["report"])
```

The rolling window is controlled by `database.incremental_update` in
`config/aqdatafusion/aqdatafusion_config.yaml`. The example configuration looks
back two days for every source, aligned to the current UTC hour, and rejects
windows longer than 14 days. Only forecast inputs look ahead: GEOS-CF
overrides `lookahead_days` to five days, while observation sources use zero
so that they never request future timestamps. A cron or NCCS wrapper can invoke this
mode at the desired cadence; the repository includes a Bash scheduler
entry point described below.

### Train a retrospective model through the runner

`model_training` conditions an interval, builds the retrospective DeepSensor
TaskLoaders, and trains one ConvNP model. Cross-validation is supplied as a
dictionary; omitting it uses all selected data for both training and testing:

```python
result = run_aqdatafusion(
    "config/testing_config.yaml",
    mode="model_training",
    start_time="2026-09-30T12:00:00Z",
    end_time="2026-10-01T12:00:00Z",
    source_keys=["ground_monitors", "GEOS-CF"],
    cv_strategy={
        "temporal": {
            "type": "explicit_split",
            "split_time": "2026-10-01T00:00:00Z",
            "train_before": True,
        },
        "spatial": {"type": "kfold", "folds": 4, "fold": 0},
    },
    training_options={"epochs": 5},
)
```

Supported temporal strategies are `explicit_split` and `kfold`; supported
spatial strategies are `kfold` and `training_sites`. A fold index is required
for fold-based strategies. The returned result retains the in-memory
conditioning result, TaskLoader bundle, and training result. The processor and
ConvNP model are saved under the configured experiment model directory with
fold-specific names when a split is used.

### Train and apply lead-specific forecast models

`forecast_training` creates one causal TaskLoader and one ConvNP model for
each value in `forecast.lead_times_hours`. `forecast.n_latest` is the common
conservative observation cutoff relative to initialization time. Historical
same-hour inputs use the derived `n_recent_hod` offset, while GEOS-CF uses the
appropriate one-indexed forecast lead channel at the target lead.

```python
run_aqdatafusion(
    "config/testing_config.yaml",
    mode="forecast_training",
    start_time="2026-09-30T00:00:00Z",
    end_time="2026-10-01T00:00:00Z",
    source_keys=["ground_monitors", "GEOS-CF"],
    training_options={"epochs": 5},
)
```

Models are saved with lead-specific directories such as `convnp_lead_24h`.
`model_forecasting` loads those models, uses only context available at
initialization, and writes gridded NetCDF forecasts with a
`forecast_lead_hours` coordinate.

```python
run_aqdatafusion(
    "config/testing_config.yaml",
    mode="model_forecasting",
    start_time="2026-10-01T00:00:00Z",
    end_time="2026-10-01T06:00:00Z",
    application_options={"filename": "predictions.nc"},
)
```

### Apply a trained model and save retrospective predictions

`model_evaluation` reloads the fold-specific processor and model, constructs
testing tasks, and writes a long-form CSV under the experiment validation
directory. Rows contain UTC time, location, pollutant, truth, model mean, and
model standard deviation. GEOS-CF and nearest-monitor retrospective baselines
are included by default; posterior samples are optional:

```python
result = run_aqdatafusion(
    "config/testing_config.yaml",
    mode="model_evaluation",
    start_time="2026-09-30T12:00:00Z",
    end_time="2026-10-01T12:00:00Z",
    source_keys=["ground_monitors", "GEOS-CF"],
    cv_strategy={"spatial": {"type": "kfold", "folds": 4, "fold": 0}},
    evaluation_options={"sample_posterior": True, "n_samples": 5, "seed": 0},
)
```

Records are written only for observed monitor values. Missing pollutant values
in the testing target are filled before DeepSensor builds the tasks, so no
timestamp is dropped because another pollutant is missing; the original mask is
then re-applied to the prediction records.

Metric calculation and aggregation across completed folds belong to the later
validation workflow. Forecasting baselines are deferred: future work must
select the appropriate GEOS-CF lead day and use measurements no newer than the
forecast zero-hour for nearest-monitor and monitor time-of-day baselines.

### Apply a trained model to a gridded domain

`model_application` applies a saved fold model to aligned context data and a
regular latitude-longitude grid. The grid defaults to the region bounds and
`output_grid.resolution_degrees`; options can override the bounds, frequency,
output filename, and posterior sampling:

```python
result = run_aqdatafusion(
    "config/testing_config.yaml",
    mode="model_application",
    start_time="2026-09-30T00:00:00Z",
    end_time="2026-10-01T00:00:00Z",
    application_options={
        # Select the saved fold model without applying a CV split to inputs.
        "model_fold_id": "spatial_4_0",
        "frequency": "1h",
        "sample_posterior": True,
        "n_samples": 5,
        "filename": "atl_hourly_predictions.nc",
    },
)
```

The NetCDF file is saved under the experiment's fold-specific `predictions`
directory. It contains one time-varying gridded field for each pollutant's
`*_mean`, `*_std`, and optional `*_sample_N` output.

### Validate completed retrospective folds

`model_validation` discovers root and fold-specific prediction CSVs under the
experiment validation directory, evaluates each pollutant independently, and
writes comparison tables and plots for ConvNP, GEOS-CF, and nearest-monitor
baselines:

```python
validation = run_aqdatafusion(
    "config/testing_config.yaml",
    mode="model_validation",
    validation_options={"fold_reporting": "pooled"},
)
```

Calculations use UTC timestamps. Time-of-day plots use the region timezone for
display. By default, pooled metrics combine all valid rows across folds. Set
`validation.retrospective.fold_reporting` to `fold_aggregate` to use the
minimum, maximum, mean, median, and standard deviation of valid fold metrics.
Metrics require the configured minimum completeness (default 80%) of paired
truth and prediction values. For each pollutant, sites with no observations
for that pollutant are excluded from the expected sample population. Posterior
samples define confidence intervals
when available; otherwise Gaussian intervals use the model mean and standard
deviation.

Results are written to `validation/model_validation/`, including pooled and
fold-level metric tables, monitor-level metrics, local-hour metrics,
confidence-interval coverage, pollutant-specific RMSE-by-hour plots,
monitor-level Taylor diagrams, and coverage plots.
Taylor plots show only the upper-right (non-negative correlation) quadrant and
use one point per monitor location.

## Update the input-data database

Database updates use a half-open UTC interval, `[start_time, end_time)`. By
default, every input marked `enabled: true` in
`config/aqdatafusion/aqdatafusion_config.yaml` is checked. Existing partitioned
files are inspected for expected timestamps, missing intervals are requested
from the registered source adapters, processed data are merged using the
`fill_missing` policy, and each source catalog is regenerated.

The update operation can be started from Python after loading the resolved
configuration:

```python
from aqdatafusion.config_management.configuration import load_configuration
from aqdatafusion.orchestration import run_database_update

configuration = load_configuration("config/default_config.yaml")
report = run_database_update(
    configuration,
    "2025-01-01T00:00:00Z",
    "2025-02-01T00:00:00Z",
)
print(report)
```

To update only selected sources, pass `source_keys`:

```python
report = run_database_update(
    configuration,
    "2025-01-01T00:00:00Z",
    "2025-02-01T00:00:00Z",
    source_keys=["GEOS-CF", "ground_monitors"],
)
```

### Update a ground-monitor database

For a region whose configuration sets
`region.ground_monitoring.provider: AirNow`, `OpenAQ`, or `SINAICA`, the database manager
registers the corresponding acquisition and preprocessing implementations
automatically. Only one ground-monitor provider is active for a region. Use the
local credentials file for AirNow/OpenAQ and select only `ground_monitors`
while testing. SINAICA requires no credentials:

```python
from aqdatafusion.config_management.configuration import load_configuration
from aqdatafusion.orchestration import run_database_update

configuration = load_configuration(
    "config/testing_config.yaml",
    require_credentials=True,
)
report = run_database_update(
    configuration,
    "2026-08-04T00:00:00Z",
    "2026-08-08T00:00:00Z",
    source_keys=["ground_monitors"],
    conflict_policy="fill_missing",
)
print(report)
```

Database-update intervals are half-open: `[start_time, end_time)`. The example
therefore includes August 4–7. The AirNow adapter translates this interval to
the API's inclusive hourly `endDate`, uses the configured region bounds, and
retrieves the verified historical response format (`dataType=C`,
`monitorType=2`). It returns preliminary AQS site identifiers and temporary
unit columns; the AirNow preprocessor converts gaseous PPM to PPB, applies
source-specific QC, maps the AQS identifier to ChemML's `site_id`, and removes
temporary unit columns before archiving.

The testing configuration writes point-data CSV partitions beneath its
configured `ground_monitors` path. Existing valid values are preserved and a
later `fill_missing` run can back-fill observations returned by a repeat API
query. An empty source directory is treated as an empty database and is
initialized by the first update.

For OpenAQ, the adapter discovers locations in the configured region and
queries the sensor-specific v3 measurements endpoint. It converts PM2.5 and
PM10 to µg/m³ and trace gases to ppb, applies the same configured bounds as
AirNow, and reconciles multiple sensors by filling missing values and selecting
the highest sensor ID when valid values conflict.

For SINAICA, set `ground_monitoring.provider: "SINAICA"` in the local region
configuration, reference that region from the master configuration, and load
with `require_credentials=False`. Use the same bounded update call above.
The adapter discovers stations live and requests hourly automatic data only.
Validated readings take priority over crude readings after applying explicit
OpenAQ-aligned UTC midpoint mappings and numeric QC. Timestamp rules currently
cover Valle de Mexico network 119; other networks are reported and skipped.
Unknown source-quality flags remain an explicit limitation. See
[Data Sources](data_sources.md#sinaica) and
[Configuration](configuration.md#input-data-configuration) for details of the mappings and
settings. Do not mix provider archives in the same existing ground-monitor
directory: use a separate configured path when comparing or changing providers.

The default behavior fills missing timestamps and values and replaces an
existing point-monitor record when the same unique site ID and timestamp are
returned by a newer acquisition. Implemented dataset-specific adapters are registered
automatically when their configured sources are selected. Use
`conflict_policy="replace_partition"` or
`override=True` only when an affected partition should be replaced. AirNow is
registered automatically for AirNow regions; unavailable or still-planned
sources are reported without silently fabricating data.

Database files are stored using the partition and format configured in
`config/inputs/input_data_config.yaml`: NetCDF for gridded data and CSV for
point data. Temporary downloads and staged writes use a per-run `.tmp`
directory, which is cleaned after the update. A regenerated `catalog.json` is
written in each source directory as a confirmation of the files on disk.
Built-in acquisition and preprocessing adapters are selected through the
`SourceRegistry`. Custom registries can be passed to `DatabaseManager`, while
explicit `data_sources` and `preprocessors` mappings continue to override the
registered defaults.
Each update also returns an `integrity` section for every selected source.
Availability gaps appear as warnings; malformed partitions, duplicate records,
grid/schema mismatches, and catalog inconsistencies mark that source as failed.
To check an existing database without acquiring data, use
`DatabaseManager.verify_database_integrity(source_key)`.

### Read and visualize an existing database

Use the public `DatabaseManager.read_database()` method to inspect data already
stored on disk without starting an acquisition. It returns a pandas DataFrame
for point-monitor sources and an xarray Dataset for gridded sources:

```python
from aqdatafusion.config_management.configuration import load_configuration
from aqdatafusion.data_management import DatabaseManager

configuration = load_configuration("config/default_config.yaml")
manager = DatabaseManager(configuration)
ground_data = manager.read_database("ground_monitors")
geos_cf_data = manager.read_database("GEOS-CF")
print(ground_data.head())
print(geos_cf_data)
```

The shared `plot_data_map()` helper in `aqdatafusion.utils` accepts either
format and uses the configured regional bounds. It selects the nearest
timestamp for both gridded and point data, averages over time by default, and
selects the first auxiliary dimension (for example, GEOS-CF analysis/lead day
zero) unless `dimension_selection` is supplied:

```python
from aqdatafusion.utils import plot_data_map

figure, axes = plot_data_map(
    geos_cf_data,
    variable="no2",
    configuration=configuration,
    timestamp="2026-08-05T15:00:00Z",
    dimension_selection={"forecast_lead_day": 0},
    title="GEOS-CF NO₂",
)
```

Cartopy coastlines, political boundaries, lakes, and available regional road
layers are used by default. The helper uses the configured
`filepaths.data_sources.cartopy_cache` directory and attempts to download
missing Natural Earth layers. Set `download_basemap=False` for offline-only
plotting; missing optional layers are omitted while the data plot remains
available. The introductory
[data-acquisition notebook](examples/01_data_acquisition.ipynb) demonstrates
bounded updates, database summaries, maps, timestamp comparisons, and time
series.

### Prepare training and testing data for DeepSensor

The Phase 3 conditioning workflow loads the selected local database sources,
creates a common half-hour-centered hourly timeline, applies source prefixes,
aggregates higher-frequency data, aligns each source, and fits or loads a
DeepSensor `DataProcessor` using the training partition only. The processor is
then applied to the testing partition:

```python
from aqdatafusion.config_management.configuration import load_configuration
from aqdatafusion.data_management import DatabaseManager
from aqdatafusion.data_conditioning import prepare_training_testing_data

configuration = load_configuration("config/default_config.yaml")
manager = DatabaseManager(configuration)

result = prepare_training_testing_data(
    manager,
    start_time="2026-01-01T00:00:00Z",
    end_time="2026-02-01T00:00:00Z",
    temporal_split=True,             # default 70/30 time split
    train_before_split=True,
    spatial_training_sites=0.75,     # train on 75% of monitor sites
    spatial_folds=4,
    spatial_fold=0,
)

training = result.training
testing = result.testing
processor = result.processor
```

`training` and `testing` are source-keyed dictionaries containing the
normalized pandas or xarray objects. The corresponding unnormalized objects
are available as `result.raw_training` and `result.raw_testing`; split and
alignment details are in `result.metadata`. With no temporal or spatial split
arguments, both partitions contain all aligned data. Temporal data can instead
be split at an explicit `temporal_split_time`, or every n-th timestamp can be
held out with `temporal_folds` and `temporal_fold`. Set `train_before_split` to
`False` to train on the period after an explicit split.

Spatial cross-validation accepts a training site count (for example, `5`), a
fraction (`0.75`), or a percentage string (`"75%"`). The fold assignment is
deterministic, covers every site in testing at least once, and balances site
reuse when more folds are requested than are needed for complete coverage.
When `ground_monitors.use_as_context` is enabled, `result.testing_context`
contains the ground-monitor observations from the training sites at testing
times. This is the context partition used by the retrospective DeepSensor
testing loader; `result.raw_testing_context` provides its unnormalized form.
It is transformed with the same processor fitted on the training partition.
The alignment mode defaults to `retrospective`; set `workflow.mode` to
`forecasting` in `config/aqdatafusion/aqdatafusion_config.yaml` for causal
prior-value matching. Use `load_and_align_sources()` directly when
normalization and train/test splitting are not needed.

### Reusable retrospective conditioning entry point

Use `run_conditioning()` when a later workflow stage needs conditioned data in
the same Python process:

```python
from aqdatafusion.data_conditioning import run_conditioning

result = run_conditioning(
    "config/testing_config.yaml",
    source_keys=["ground_monitors", "GEOS-CF", "TROPOMI", "VIIRS"],
    start_time="2026-09-30T12:00:00Z",
    end_time="2026-10-01T12:00:00Z",
    temporal_split=True,
    temporal_split_time="2026-10-01T00:00:00Z",
    force_fit=True,
)
```

The function loads local databases, applies prefixes and dataset-specific
features, creates the common timeline, performs temporal and spatial splits,
and fits or reuses the experiment/fold-specific DeepSensor processor. Raw and
normalized partitions are returned in `TrainingTestingData`. Conditioned
datasets remain in memory; the processor is the only conditioning artifact
saved to the experiment model directory.

The command-line wrapper provides the same preparation for inspection or use by
a future full workflow:

```bash
python scripts/condition_data.py \
  --config config/testing_config.yaml \
  --start-time 2026-09-30T12:00:00Z \
  --end-time 2026-10-01T12:00:00Z \
  --temporal-split \
  --temporal-split-time 2026-10-01T00:00:00Z \
  --force-fit
```

It prints a source summary and does not write conditioned datasets. Full
retrospective training, testing, evaluation, and NCCS Slurm submission remain
future workflow work.

### Build retrospective DeepSensor task loaders

Phase 4 provides a TaskLoader construction layer for the conditioned result:

```python
from aqdatafusion.data_conditioning import build_task_loaders

loaders = build_task_loaders(result, configuration)
```

The target is one ground-monitor Dataset containing the configured output
pollutants in their configured order. When `ground_monitors.use_as_context` is
enabled, the same multi-pollutant Dataset is the first context set and is
linked to the target with `(0, 0)`. Training uses `split` sampling for both
linked monitor sets; testing uses training-site monitors at testing times as
context and held-out monitors as targets, both with `all` sampling. Other
available sources, including land cover, are added as context in their
conditioned source order.

Configured `time_of_day` and `day_of_week` features are represented as compact
UTC cyclic sine/cosine auxiliary variables at the targets. They use a one-cell
spatial auxiliary grid and are expanded by DeepSensor at sampled target
locations, avoiding a full time-by-grid materialization.

### Train a retrospective ConvNP

The Phase 4 ConvNP wrapper consumes the conditioned data and TaskLoader bundle
without persisting conditioned datasets:

```python
from aqdatafusion.forecasting import ConvNPWrapper

model_runner = ConvNPWrapper(result.processor, loaders, configuration)
training = model_runner.train(
    training_dates=training_dates,
    validation_dates=testing_dates,
    model_directory="/path/to/experiment/model",
)
```

Model and trainer imports are lazy. The configured default training stride
selects one interleaved subset of tasks per epoch, matching the legacy runner;
the complete task set is covered over a stride cycle. The best model is saved
when `training.save_best_model` is enabled. Saved model directories contain
the DeepSensor model configuration and weights; the DataProcessor continues
to be managed separately by the Phase 3 processor lifecycle.

The conditioning workflow adds source-prefixed derived features in memory.
GEOS-CF receives `GEOS-CF_aod550`, the sum of its seven configured aerosol
optical-depth components, and `GEOS-CF_windspeed`, calculated from `u2m` and
`v2m`. Missing GEOS-CF inputs required for these features are errors.

VIIRS, PACE, and TROPOMI receive UTC day-of-week means and seven-day rolling
means. TEMPO NO2, TEMPO O3, and GOES-ABI receive UTC day-of-week/hour means
and seven-day rolling means calculated separately for each hour. Retrospective
rolling windows are centered; forecasting windows use the preceding seven
days. Partial windows are supported, and a period with no observations
produces an all-NaN feature.

Calendar and rolling statistics are fitted from the training partition only
and then applied to both training and testing partitions. Feature variables
are retained in the in-memory conditioned datasets and are not written back to
the source databases.

For a scheduled rolling update, call `run_incremental_database_update()`:

```python
from aqdatafusion.orchestration import run_incremental_database_update

report = run_incremental_database_update(configuration)
```

The function reads `database.incremental_update` from the AQ-data-fusion
configuration, aligns the system time to the UTC hour, and updates the
configured lookback/lookahead window. `max_window_days` rejects accidentally
oversized requests. Scheduling is intentionally left to cron or an NCCS batch
wrapper; there is no enable/disable flag in the Python configuration.

Every explicit or rolling database update also writes a human-readable report
under the configured `filepaths.working.logs_directory`. Reports are named with
the operation and UTC run-start time, for example
`incremental_database_update_20261118T190000.000000Z.txt`. The returned report
contains the generated path under `operational_report_path`. Reports older than
`database.operational_logging.retain_days` are removed during a later update;
the default retention period is 365 days. Cleanup only targets these
per-operation text reports and does not remove the general experiment log.
Each source result also records its elapsed wall time in seconds, both in the
structured report and in the source summary section of the text report.

Each source in a rolling update uses the global
`database.incremental_update` window unless its entry under `inputs` in
`config/aqdatafusion/aqdatafusion_config.yaml` overrides it. VIIRS, for example,
looks back 21 days because its granules are published about one to two weeks
after acquisition. All sources are still written by one update call and one
operational report. Within each window, only the contiguous runs of missing
timestamps are requested, so already-stored days are not downloaded again.

A source with `publication_latency_days` records each unavailable timestamp in
`.acquisition_attempts.json` inside its data directory. The timestamp is not
requested again once an attempt has been made at least that many days after
it. Before that point, it is retried on each run. Until a timestamp settles,
the integrity check continues to report it as unavailable.

### Schedule rolling database updates

The repository includes `scripts/update_database_incremental.sh` as a
scheduler entry point. It activates the `chemml` Conda environment and runs
`run_aqdatafusion(mode="incremental_database_update")` with credential checking
enabled. It uses `config/default_config.yaml` by default; edit the
`CONFIG_PATH` line in the script to select another master configuration.

Make the script executable and test it manually before scheduling it:

```bash
chmod +x scripts/update_database_incremental.sh
scripts/update_database_incremental.sh
```

For example, a daily cron entry from the repository root could be:

```cron
15 2 * * * /path/to/ChemML/scripts/update_database_incremental.sh >> /path/to/ChemML/cron.log 2>&1
```

The script exits with status 1 when the update reports failures and status 2
when Conda is unavailable. Detailed per-run reports are written to the
configured `logs_directory`; cron installation and scheduler-specific setup
remain operator responsibilities.

For configuration-only mode, a valid `run_aqdatafusion()` result contains:

- `status`: `configuration_loaded`.
- `message`: explains that configuration-only mode does not start a database update.
- `configuration`: the resolved configuration dictionary.
- `warnings`: missing credentials, unavailable paths, and other non-fatal warnings.

When `require_credentials=True`, a successful run returns `credentials_checked`.
If credential collection fails or a remote check reports invalid credentials,
it returns `credentials_failed` with an `errors` list. Network failures that
prevent verification are reported as warnings. If the configuration itself
cannot be loaded, it returns `configuration_failed` with an `errors` list. It
does not start data access, preprocessing, training, forecasting, or
evaluation yet.

## Current limitations

The local database loading, common-time alignment, train/test splitting,
dataset-specific feature engineering, and DeepSensor processor workflow are
implemented. The DeepSensor model-training and forecasting pipeline, and full
NCCS workflow optimization remain under development. See
[PROJECT.md](../PROJECT.md) for implementation-testing status and remaining
work.

## Tests

Activate the project environment before running tests:

```bash
conda activate chemml
```

Run the configuration, credential-management, and runner tests with:

```bash
python -m pytest tests/
```
