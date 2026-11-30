"""Composable source loading and model-facing conditioning."""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

from aqdatafusion.data_conditioning.prefixes import apply_variable_prefix
from aqdatafusion.data_management import DatabaseManager


def load_conditioned_sources(
    manager: DatabaseManager,
    source_keys: Optional[Sequence[str]] = None,
    *,
    apply_prefixes: bool = True,
    **selection: Any,
) -> dict[str, Any]:
    """Load configured sources and optionally apply model-facing prefixes."""

    loaded = manager.read_databases(source_keys, **selection)
    if not apply_prefixes:
        return loaded
    return {
        source_key: apply_variable_prefix(data, source_key, manager.configuration)
        for source_key, data in loaded.items()
        if data is not None
    }


__all__ = ["load_conditioned_sources"]
