"""Compatibility import; implementation lives in memory_core.session."""
import sys as _sys
from .memory_core import session as _implementation

_sys.modules[__name__] = _implementation
