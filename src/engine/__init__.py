"""
Simulation back-ends. `get("cpp")` returns the compiled C++ engine (falls back to Python
with a warning if it has not been built); `get("python")` returns the NumPy reference.
Build the C++ engine once with:   python setup.py build_ext --inplace
"""
from __future__ import annotations

import warnings

from . import reference

try:
    from . import _powersim as cpp  # type: ignore
    CPP_AVAILABLE = True
except ImportError:  # not built yet
    cpp = None
    CPP_AVAILABLE = False


def get(name: str = "cpp"):
    if name == "cpp":
        if CPP_AVAILABLE:
            return cpp
        warnings.warn("C++ engine not built; using the Python reference. Run: python setup.py build_ext --inplace")
        return reference
    if name == "python":
        return reference
    raise ValueError(f"unknown engine {name!r}")
