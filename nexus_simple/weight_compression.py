"""Compatibility import; implementation lives in runtimes.weight_compression."""
import sys as _sys
from .runtimes import weight_compression as _implementation

_sys.modules[__name__] = _implementation
