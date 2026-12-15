"""Keep native simulator logging out of machine-readable CLI responses."""

import os
import sys
from typing import TextIO


def result_stream() -> TextIO:
    """Reserve the original stdout for results. Call only from a process entry point."""
    sys.stdout.flush()
    output = os.fdopen(os.dup(1), "w", encoding="utf-8")
    # Native libraries can flush stdout even at interpreter exit.
    os.dup2(2, 1)
    return output
