"""Compatibility alias for legacy dashboard and tools imports."""

import sys
from typing import TYPE_CHECKING

from alpha_gym.remote import tunnel

if TYPE_CHECKING:
    from alpha_gym.remote.tunnel import SSHTunnel as SSHTunnel

sys.modules[__name__] = tunnel
