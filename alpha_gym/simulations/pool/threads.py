"""Keep BLAS from starting a second, nested pool in each simulator process."""

from __future__ import annotations

import os

_BLAS_VARS = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
_limiter = None


def configure_worker():
    """Use only as a spawned process initializer. Respect explicit library limits."""
    global _limiter
    explicit = any(os.environ.get(key) for key in _BLAS_VARS)
    for key in _BLAS_VARS:
        os.environ.setdefault(key, "1")
    if explicit:
        return
    # NumPy can be imported while Python is bootstrapping a spawned process.
    # Environment variables alone cannot reconfigure an already loaded BLAS.
    try:
        from threadpoolctl import threadpool_limits  # type: ignore[import-untyped]
    except ImportError:
        return
    _limiter = threadpool_limits(limits=1, user_api="blas")
