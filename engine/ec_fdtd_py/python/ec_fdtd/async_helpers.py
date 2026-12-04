"""Event-driven asyncio helpers for non-blocking GPU events, readbacks, offscreen rendering, field streaming, and native Window pumping."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from ._ec_fdtd import (
    FieldStreamer,
    FieldView,
    GpuEvent,
    OffscreenRenderer,
    PendingArrayReadback,
    PendingImageReadback,
    PendingProbeReadback,
    Simulation,
    SliceCamera,
    StreamFrame,
    VolumeCamera,
    Window,
)

if TYPE_CHECKING:
    from ._ec_fdtd import Axis, FieldName


def _wait_for_on_ready(register: Callable[[Callable[[], None]], None]) -> asyncio.Future[None]:
    """Bridge a Rust `on_ready(cb)` completion hook onto the running asyncio loop with zero polling."""
    loop = asyncio.get_running_loop()
    fut: asyncio.Future[None] = loop.create_future()

    def _resolve() -> None:
        if not fut.done():
            fut.set_result(None)

    def _on_gpu_ready() -> None:
        try:
            loop.call_soon_threadsafe(_resolve)
        except RuntimeError:
            # Event loop closed before the GPU callback arrived.
            pass

    register(_on_gpu_ready)
    return fut


async def await_event(event: GpuEvent) -> None:
    """Await a :class:`GpuEvent` without polling or blocking the Python ``asyncio`` event loop."""
    if event.is_ready:
        return
    await _wait_for_on_ready(event.on_ready)


async def await_readback(
    pending: PendingProbeReadback,
    poll_interval_s: float = 0.0,
) -> NDArray[np.float32]:
    """Await a :class:`PendingProbeReadback` via event-driven ``on_ready`` wakeup (zero polling).

    ``poll_interval_s`` is accepted for backward compatibility and ignored.
    """
    del poll_interval_s
    while True:
        data = pending.try_take()
        if data is not None:
            return data
        if pending.is_consumed:
            raise RuntimeError("PendingProbeReadback was already consumed")
        await _wait_for_on_ready(pending.on_ready)


async def read_probes_async(
    sim: Simulation,
    poll_interval_s: float = 0.0,
) -> NDArray[np.float32]:
    """Asynchronously read all GPU-recorded probe samples without blocking ``asyncio``."""
    pending = sim.begin_read_probes()
    if pending is None:
        return np.zeros((0, sim.num_probes), dtype=np.float32)
    return await await_readback(pending, poll_interval_s=poll_interval_s)


async def await_image_readback(
    pending: PendingImageReadback,
    poll_interval_s: float = 0.0,
) -> NDArray[np.uint8]:
    """Await a :class:`PendingImageReadback` via event-driven ``on_ready`` wakeup (zero polling).

    ``poll_interval_s`` is accepted for backward compatibility and ignored.
    """
    del poll_interval_s
    while True:
        img = pending.try_take()
        if img is not None:
            return img
        if pending.is_consumed:
            raise RuntimeError("PendingImageReadback was already consumed")
        await _wait_for_on_ready(pending.on_ready)


async def render_volume_async(
    renderer: OffscreenRenderer,
    sim: Simulation | FieldView,
    camera: VolumeCamera | None = None,
    poll_interval_s: float = 0.0,
) -> NDArray[np.uint8]:
    """Asynchronously render one 3D volume RGBA frame without blocking ``asyncio``."""
    pending = renderer.begin_render_volume(sim, camera=camera)
    return await await_image_readback(pending, poll_interval_s=poll_interval_s)


async def render_slice_async(
    renderer: OffscreenRenderer,
    sim: Simulation | FieldView,
    camera: SliceCamera | None = None,
    poll_interval_s: float = 0.0,
) -> NDArray[np.uint8]:
    """Asynchronously render one 2D Z-slice RGBA frame without blocking ``asyncio``."""
    pending = renderer.begin_render_slice(sim, camera=camera)
    return await await_image_readback(pending, poll_interval_s=poll_interval_s)


async def await_array_readback(
    pending: PendingArrayReadback,
    poll_interval_s: float = 0.0,
) -> NDArray[np.float32]:
    """Await a :class:`PendingArrayReadback` via event-driven ``on_ready`` wakeup (zero polling).

    ``poll_interval_s`` is accepted for backward compatibility and ignored.
    """
    del poll_interval_s
    while True:
        arr = pending.try_take()
        if arr is not None:
            return arr
        if pending.is_consumed:
            raise RuntimeError("PendingArrayReadback was already consumed")
        await _wait_for_on_ready(pending.on_ready)


async def read_slice_async(
    sim: Simulation,
    field: FieldName,
    axis: Axis = "z",
    index: int = 0,
    stride: int | tuple[int, int] | None = None,
    poll_interval_s: float = 0.0,
) -> NDArray[np.float32]:
    """Asynchronously read a 2D field slice without blocking ``asyncio``."""
    pending = sim.begin_read_slice(field, axis=axis, index=index, stride=stride)
    return await await_array_readback(pending, poll_interval_s=poll_interval_s)


async def read_field_async(
    sim: Simulation,
    field: FieldName,
    poll_interval_s: float = 0.0,
) -> NDArray[np.float32]:
    """Asynchronously read a full 3D field without blocking ``asyncio``."""
    pending = sim.begin_read_field(field)
    return await await_array_readback(pending, poll_interval_s=poll_interval_s)


async def stream_frames_async(
    streamer: FieldStreamer,
    poll_interval_s: float = 0.0,
) -> AsyncIterator[StreamFrame]:
    """Yields completed :class:`StreamFrame`s from a :class:`FieldStreamer` inside ``asyncio``.

    Uses event-driven wakeups (``FieldStreamer.on_next_ready``) with zero polling sleep loops,
    yielding frames until ``streamer.finish()`` has been called and all remaining in-flight and
    ready frames have been drained. ``poll_interval_s`` is accepted for backward compatibility
    and ignored.
    """
    del poll_interval_s
    while True:
        frame = streamer.try_next()
        if frame is not None:
            yield frame
            continue
        if streamer.is_finished and streamer.in_flight == 0 and streamer.ready_count == 0:
            break
        await _wait_for_on_ready(streamer.on_next_ready)


async def pump_window_until_closed(
    win: Window,
    fps: float = 60.0,
) -> None:
    """Keep pumping a :class:`Window` interactively inside an ``asyncio`` loop until closed."""
    interval = 1.0 / max(fps, 1.0)
    while win.poll(timeout_ms=0.0, redraw=False):
        await asyncio.sleep(interval)
