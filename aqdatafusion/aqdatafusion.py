"""High-level entry point for the ChemML air-quality data-fusion workflow.

The workflow stages will be added as the data-ingest, preprocessing, model,
forecasting, and validation systems are implemented. For now, the runner
loads and validates the selected configuration and returns a status summary.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Union

from aqdatafusion.config_management.configuration import (
    ConfigurationError,
    load_configuration,
)
from aqdatafusion.config_management.credentials import manage_credentials


def run_aqdatafusion(
    config_path: Union[str, Path] = "config/default_config.yaml",
    *,
    require_credentials: bool = False,
    prompt_credentials: bool = True,
    mode: str = "forecast",
    start_time: Optional[Any] = None,
    end_time: Optional[Any] = None,
    source_keys: Optional[Sequence[str]] = None,
    conflict_policy: str = "fill_missing",
    override: bool = False,
    cv_strategy: Optional[Mapping[str, Any]] = None,
    force_fit: bool = False,
    training_options: Optional[Mapping[str, Any]] = None,
    evaluation_options: Optional[Mapping[str, Any]] = None,
    application_options: Optional[Mapping[str, Any]] = None,
    validation_options: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Run the currently implemented portion of the AQ-data-fusion workflow.

    Parameters
    ----------
    config_path:
        Master configuration file to load.
    require_credentials:
        Require the local credentials file and required credential values while
        loading the configuration. Leave false for runs that do not need them.
    prompt_credentials:
        Allow credential prompts when credentials are missing or remotely
        invalid. Set false for non-interactive scheduled runs.
    mode:
        ``"forecast"`` preserves the configuration-only runner; use
        ``"database_update"`` for an explicit interval or
        ``"incremental_database_update"`` for the configured rolling window;
        use ``"model_training"`` for retrospective ConvNP training,
        ``"forecast_training"`` for lead-specific forecast model training, or
        ``"model_forecasting"`` to apply saved lead-specific models, or
        ``"model_evaluation"`` to apply a saved fold model, or
        ``"model_application"`` to produce gridded NetCDF predictions, or
        ``"model_validation"`` to aggregate retrospective fold results.
    start_time, end_time, source_keys, conflict_policy, override:
        Options passed to database-update mode.
    cv_strategy:
        Optional mapping describing temporal and spatial retrospective splits
        for model-training mode.
    force_fit, training_options:
        Processor and ConvNP training options for model-training mode.

    Returns
    -------
    dict
        A status summary containing ``status``, ``message``, ``configuration``,
        and ``warnings``. Configuration errors are returned in the dictionary
        rather than raised so callers can handle run status uniformly.
    """

    if mode not in {
        "forecast",
        "database_update",
        "incremental_database_update",
        "model_training",
        "forecast_training",
        "model_forecasting",
        "model_evaluation",
        "model_application",
        "model_validation",
    }:
        return {
            "status": "invalid_mode",
            "message": f"Unsupported AQ-data-fusion mode: {mode!r}.",
            "configuration": None,
            "warnings": [],
            "errors": [
                "mode must be 'forecast', 'database_update', "
                "'incremental_database_update', 'model_training', "
                "'forecast_training', or "
                "'model_forecasting', 'model_evaluation', 'model_application', "
                "or 'model_validation'"
            ],
        }
    if mode == "database_update" and (start_time is None or end_time is None):
        return {
            "status": "database_update_failed",
            "message": "Database-update mode requires start_time and end_time.",
            "configuration": None,
            "warnings": [],
            "errors": ["start_time and end_time are required"],
        }
    if mode in {"model_training", "forecast_training", "model_forecasting", "model_evaluation", "model_application"} and (start_time is None or end_time is None):
        return {
            "status": f"{mode}_failed",
            "message": f"{mode} requires start_time and end_time.",
            "configuration": None,
            "warnings": [],
            "errors": ["start_time and end_time are required"],
        }

    try:
        # Load first without requiring credentials so that manage_credentials()
        # can locate the credentials file and prompt for missing values.
        configuration = load_configuration(config_path, require_credentials=False)
    except ConfigurationError as error:
        return {
            "status": "configuration_failed",
            "message": "The AQ-data-fusion configuration could not be loaded.",
            "configuration": None,
            "warnings": [],
            "errors": [issue.as_dict() for issue in error.report.errors],
        }

    credential_check = None
    if require_credentials:
        try:
            credential_check = manage_credentials(
                config_path,
                verify_remote=True,
                **({"prompt_credentials": False} if not prompt_credentials else {}),
            )
        except (ConfigurationError, OSError, ValueError, EOFError) as error:
            return {
                "status": "credentials_failed",
                "message": "Credentials could not be collected or verified.",
                "configuration": configuration,
                "warnings": configuration.get("warnings", []),
                "errors": [str(error)],
            }

        if credential_check.get("status") == "invalid":
            return {
                "status": "credentials_failed",
                "message": credential_check.get("message", "Credentials are invalid."),
                "configuration": configuration,
                "warnings": configuration.get("warnings", [])
                + credential_check.get("warnings", []),
                "credentials": credential_check,
                "errors": credential_check.get("errors", []),
            }

        try:
            # Confirm that the saved credentials now satisfy the required
            # credential fields before allowing the run to continue.
            configuration = load_configuration(config_path, require_credentials=True)
        except ConfigurationError as error:
            return {
                "status": "credentials_failed",
                "message": "Saved credentials did not pass configuration validation.",
                "configuration": configuration,
                "warnings": configuration.get("warnings", []),
                "credentials": credential_check,
                "errors": [issue.as_dict() for issue in error.report.errors],
            }

    if mode in {"database_update", "incremental_database_update"}:
        from aqdatafusion.orchestration import run_database_update
        from aqdatafusion.orchestration import run_incremental_database_update

        try:
            if mode == "incremental_database_update":
                report = run_incremental_database_update(
                    configuration,
                    source_keys=source_keys,
                    conflict_policy=conflict_policy,
                    override=override,
                )
            else:
                report = run_database_update(
                    configuration,
                    start_time,
                    end_time,
                    source_keys=source_keys,
                    conflict_policy=conflict_policy,
                    override=override,
                )
        except (OSError, ValueError, RuntimeError) as error:
            return {
                "status": "database_update_failed",
                "message": "The input-data database update failed.",
                "configuration": configuration,
                "warnings": configuration.get("warnings", []),
                "errors": [str(error)],
            }
        failed = [
            key for key, value in report.get("sources", {}).items()
            if value.get("status") == "failed"
        ]
        updated = [
            key for key, value in report.get("sources", {}).items()
            if value.get("status") == "updated"
        ]
        if failed:
            message = "Input-data database update completed with source failures."
        elif updated:
            message = "Input-data database update completed."
        else:
            message = "Input-data database already covered the requested interval; no update was needed."
        return {
            "status": "database_update_failed" if failed else "database_updated",
            "message": message,
            "configuration": configuration,
            "warnings": configuration.get("warnings", []) + report.get("warnings", []),
            "report": report,
            **({"credentials": credential_check} if credential_check is not None else {}),
        }

    if mode == "model_training":
        from aqdatafusion.orchestration import run_model_training

        try:
            training_result = run_model_training(
                configuration,
                start_time,
                end_time,
                source_keys=source_keys,
                cv_strategy=cv_strategy,
                force_fit=force_fit,
                training_options=training_options,
            )
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            return {
                "status": "model_training_failed",
                "message": "The retrospective model-training workflow failed.",
                "configuration": configuration,
                "warnings": configuration.get("warnings", []),
                "errors": [str(error)],
                **({"credentials": credential_check} if credential_check is not None else {}),
            }
        return {
            **training_result,
            "configuration": configuration,
            "warnings": configuration.get("warnings", []),
            **({"credentials": credential_check} if credential_check is not None else {}),
        }

    if mode == "forecast_training":
        from aqdatafusion.orchestration import run_forecast_training

        try:
            forecast_result = run_forecast_training(
                configuration,
                start_time,
                end_time,
                source_keys=source_keys,
                force_fit=force_fit,
                training_options=training_options,
            )
        except (OSError, ValueError, KeyError, RuntimeError, TypeError) as error:
            return {
                "status": "forecast_training_failed",
                "message": "The lead-specific forecasting training workflow failed.",
                "configuration": configuration,
                "warnings": configuration.get("warnings", []),
                "errors": [str(error)],
                **({"credentials": credential_check} if credential_check is not None else {}),
            }
        return {
            **forecast_result,
            "configuration": configuration,
            "warnings": configuration.get("warnings", []),
            **({"credentials": credential_check} if credential_check is not None else {}),
        }

    if mode == "model_evaluation":
        from aqdatafusion.orchestration import run_model_evaluation

        try:
            evaluation_result = run_model_evaluation(
                configuration,
                start_time,
                end_time,
                source_keys=source_keys,
                cv_strategy=cv_strategy,
                force_fit=force_fit,
                evaluation_options=evaluation_options,
            )
        except (OSError, ValueError, KeyError, RuntimeError, TypeError) as error:
            return {
                "status": "model_evaluation_failed",
                "message": "The retrospective model-evaluation workflow failed.",
                "configuration": configuration,
                "warnings": configuration.get("warnings", []),
                "errors": [str(error)],
                **({"credentials": credential_check} if credential_check is not None else {}),
            }
        return {
            **evaluation_result,
            "configuration": configuration,
            "warnings": configuration.get("warnings", []),
            **({"credentials": credential_check} if credential_check is not None else {}),
        }

    if mode == "model_forecasting":
        from aqdatafusion.orchestration import run_model_forecasting

        try:
            forecast_result = run_model_forecasting(
                configuration,
                start_time,
                end_time,
                source_keys=source_keys,
                forecasting_options=application_options,
            )
        except (OSError, ValueError, KeyError, RuntimeError, TypeError) as error:
            return {
                "status": "model_forecasting_failed",
                "message": "The operational forecasting workflow failed.",
                "configuration": configuration,
                "warnings": configuration.get("warnings", []),
                "errors": [str(error)],
                **({"credentials": credential_check} if credential_check is not None else {}),
            }
        return {
            **forecast_result,
            "configuration": configuration,
            "warnings": configuration.get("warnings", []),
            **({"credentials": credential_check} if credential_check is not None else {}),
        }

    if mode == "model_application":
        from aqdatafusion.orchestration import run_model_application

        try:
            application_result = run_model_application(
                configuration,
                start_time,
                end_time,
                source_keys=source_keys,
                cv_strategy=cv_strategy,
                application_options=application_options,
            )
        except (OSError, ValueError, KeyError, RuntimeError, TypeError) as error:
            return {
                "status": "model_application_failed",
                "message": "The retrospective model-application workflow failed.",
                "configuration": configuration,
                "warnings": configuration.get("warnings", []),
                "errors": [str(error)],
                **({"credentials": credential_check} if credential_check is not None else {}),
            }
        return {
            **application_result,
            "configuration": configuration,
            "warnings": configuration.get("warnings", []),
            **({"credentials": credential_check} if credential_check is not None else {}),
        }

    if mode == "model_validation":
        from aqdatafusion.orchestration import run_model_validation

        try:
            validation_result = run_model_validation(
                configuration,
                start_time=start_time,
                end_time=end_time,
                validation_options=validation_options,
            )
        except (OSError, ValueError, KeyError, RuntimeError, TypeError) as error:
            return {
                "status": "model_validation_failed",
                "message": "The retrospective model-validation workflow failed.",
                "configuration": configuration,
                "warnings": configuration.get("warnings", []),
                "errors": [str(error)],
                **({"credentials": credential_check} if credential_check is not None else {}),
            }
        return {
            **validation_result,
            "configuration": configuration,
            "warnings": configuration.get("warnings", []),
            **({"credentials": credential_check} if credential_check is not None else {}),
        }

    return {
        "status": "credentials_checked" if require_credentials else "configuration_loaded",
        "message": (
            "Configuration and required credentials loaded successfully. "
            "Other AQ-data-fusion workflow functions have not been implemented yet."
            if require_credentials
            else "Configuration loaded successfully. Other AQ-data-fusion "
            "workflow functions have not been implemented yet."
        ),
        "configuration": configuration,
        "warnings": configuration.get("warnings", [])
        + (credential_check or {}).get("warnings", []),
        **({"credentials": credential_check} if credential_check is not None else {}),
    }


__all__ = ["run_aqdatafusion"]
