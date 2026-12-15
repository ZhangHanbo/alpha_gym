"""Compatibility import for the dashboard runtime module."""

import sys

from . import runtime

sys.modules[__name__] = runtime
