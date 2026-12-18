"""OpenMP runtime settings applied before PyTorch is loaded.

The pip ``torch`` wheel bundles its own ``libomp.dylib`` on macOS, which can
duplicate the OpenMP runtime already loaded from conda (for example through
``llvm-openmp``). Loading both aborts the process with ``OMP Error #15``, and
multithreaded use can segfault. Setting these variables before the first
import avoids both problems. Values already set by the user are preserved.
"""

from __future__ import annotations

import os

_DEFAULTS = {
    "KMP_DUPLICATE_LIB_OK": "TRUE",
    "OMP_NUM_THREADS": "1",
}


def configure_openmp_environment() -> None:
    """Set safe OpenMP defaults for any variable not already defined."""

    for name, value in _DEFAULTS.items():
        os.environ.setdefault(name, value)


__all__ = ["configure_openmp_environment"]
