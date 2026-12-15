"""Compatibility module for the simulator worker, including python -m launches."""

import sys

from . import worker

if __name__ == "__main__":
    worker.main()
else:
    sys.modules[__name__] = worker
