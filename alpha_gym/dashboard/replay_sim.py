"""Compatibility import for the dashboard simulation session."""

import sys

from . import session

sys.modules[__name__] = session
