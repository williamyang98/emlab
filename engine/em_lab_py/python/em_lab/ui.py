"""Offscreen renderers and the native workbench window, for looking at a run from Python.

Needs the extension to be built with the `ui` feature (the default); importing this module from a
headless build raises `ImportError`.
"""

from __future__ import annotations

import asyncio

from . import _native

if not _native.HAS_UI:
    raise ImportError(
        "em_lab was built without its `ui` feature, so em_lab.ui is unavailable. "
        "Rebuild it without --no-default-features to use it."
    )

from ._native.ui import (
    Camera3D,
    ImageReadback,
    LobeRenderer,
    OverlayRenderer,
    RenderTarget,
    SliceRenderer,
    VolumeRenderer,
    Window,
    inspect,
    render,
    run_visualiser,
)

__all__ = [
    "Camera3D",
    "ImageReadback",
    "LobeRenderer",
    "OverlayRenderer",
    "RenderTarget",
    "SliceRenderer",
    "VolumeRenderer",
    "Window",
    "inspect",
    "pump_window_until_closed",
    "render",
    "run_visualiser",
]


async def pump_window_until_closed(
    win: Window,
    fps: float = 60.0,
) -> None:
    """Keep pumping a :class:`Window` interactively inside an ``asyncio`` loop until closed."""
    interval = 1.0 / max(fps, 1.0)
    while win.poll(timeout_ms=0.0, redraw=False):
        await asyncio.sleep(interval)
