"""Compatibility import; implementation lives in runtimes.local_llm."""
import sys as _sys
from .runtimes import local_llm as _implementation

_sys.modules[__name__] = _implementation
