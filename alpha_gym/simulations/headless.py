"""Headless-rendering fallback for boxes without a hardware Vulkan driver.

WSL2 and CI machines frequently have no usable GPU Vulkan ICD, but Mesa's
**lavapipe** software rasterizer (``lvp_icd.x86_64.json``) renders on CPU.
Two obstacles stand between ManiSkill and lavapipe:

1. the Vulkan loader must be pointed at the lavapipe ICD, and
2. ``sapien.Device`` cannot *name* the lavapipe device (it has no CUDA index
   and no PCI address), while the ``RenderSystem(str)`` overload CAN select
   it by device index (``"pci:0"``).

`enable_software_rendering_fallback()` fixes both: it sets the ICD env vars
(only when unset) and patches ``sapien.render.RenderSystem`` so that a
failed device lookup retries with ``"pci:0"``. On machines with working GPU
Vulkan the patch is inert — the original constructor succeeds first.

Call it before constructing any env, e.g. in a test fixture:

    from alpha_gym.simulations.headless import enable_software_rendering_fallback
    enable_software_rendering_fallback()
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

log = logging.getLogger(__name__)

_LVP_ICD = Path("/usr/share/vulkan/icd.d/lvp_icd.x86_64.json")
_patched = False


def enable_software_rendering_fallback() -> bool:
    """Install the lavapipe fallback. Returns True if the patch is active.

    Idempotent; safe to call on any platform (no-op when sapien is missing
    or no lavapipe ICD exists).
    """
    global _patched
    if _patched:
        return True

    # sapien's import-time "_vulkan_tricks" may have already pointed the
    # loader at its bundled nvidia_icd.json — its own warning admits that
    # file "may not work" (it doesn't, on WSL2). Reclaim that case; leave a
    # user-configured ICD untouched.
    current = os.environ.get("VK_ICD_FILENAMES", "")
    if _LVP_ICD.exists() and (not current or "sapien/vulkan_library" in current):
        os.environ["VK_ICD_FILENAMES"] = str(_LVP_ICD)
        os.environ["VK_DRIVER_FILES"] = str(_LVP_ICD)

    try:
        import sapien.render as sr
    except ImportError:
        return False

    real_render_system = sr.RenderSystem

    class _FallbackRenderSystem(real_render_system):  # type: ignore[misc,valid-type]
        def __init__(self, device=None):
            try:
                if device is None:
                    super().__init__()
                else:
                    super().__init__(device)
            except RuntimeError:
                log.warning(
                    "render device %r unavailable; falling back to software "
                    "Vulkan device 'pci:0' (lavapipe)",
                    device,
                )
                super().__init__("pci:0")

    sr.RenderSystem = _FallbackRenderSystem
    _patched = True
    return True


__all__ = ["enable_software_rendering_fallback"]
