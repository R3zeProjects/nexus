"""Compatibility import; implementation lives in memory_core.patterns."""
import sys as _sys
from .memory_core import patterns as _implementation

_sys.modules[__name__] = _implementation
