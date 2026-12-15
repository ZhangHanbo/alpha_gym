"""Compatibility import for the dashboard server module."""

import sys

from . import server

if __name__ == "__main__":
    server.main()
else:
    sys.modules[__name__] = server
