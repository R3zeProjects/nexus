"""Compatibility import; implementation lives in memory_core.controller."""
import sys as _sys
from .memory_core import controller as _implementation

_sys.modules[__name__] = _implementation
