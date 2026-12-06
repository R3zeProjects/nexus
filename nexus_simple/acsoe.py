"""Compatibility import; implementation lives in runtimes.acsoe."""
import sys as _sys
from .runtimes import acsoe as _implementation

_sys.modules[__name__] = _implementation
