"""Event-driven asyncio helpers for non-blocking GPU events, probe tickets, readbacks, offscreen rendering, field streaming, and native Window pumping."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from typing import TYPE_CHECKING, Any, Protocol, TypeVar

import numpy as np
from numpy.typing import NDArray

from ._ec_fdtd import (
    FieldStreamer,
    GpuEvent,
    Simulation,
    StreamFrame,
    Window,
)

if TYPE_CHECKING:
    from ._ec_fdtd import Axis, FieldTargetName

_T_co = TypeVar("_T_co", covariant=True)


class _ReadbackHandle(Protocol[_T_co]):
    @property
    def is_consumed(self) -> bool: ...
    def try_take(self) -> _T_co | None: ...
    def on_ready(self, callback: Callable[[], None]) -> None: ...


class _ProbeTicketHandle(Protocol[_T_co]):
    @property
    def is_empty(self) -> bool: ...
    @property
    def is_consumed(self) -> bool: ...
    def try_take(self) -> _T_co | None: ...
    def on_ready(self, callback: Callable[[], None]) -> None: ...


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


async def _await_event(event: GpuEvent) -> None:
    """Powers ``await event`` on :class:`GpuEvent` via event-driven ``on_ready`` wakeup."""
    if event.is_ready:
        return
    await _wait_for_on_ready(event.on_ready)


async def _await_readback(pending: _ReadbackHandle[_T_co]) -> _T_co:
    """Powers ``await pending`` on all ``*Readback`` handles via event-driven ``on_ready`` wakeup."""
    while True:
        data = pending.try_take()
        if data is not None:
            return data
        if pending.is_consumed:
            raise RuntimeError(f"{type(pending).__name__} was already consumed")
        await _wait_for_on_ready(pending.on_ready)


async def _await_probe_ticket(ticket: _ProbeTicketHandle[Any]) -> Any:
    """Powers ``await ticket`` and ``await ticket.get_async()`` on probe tickets.

    Resolves immediately to ``None`` with zero overhead when ``ticket.is_empty`` is ``True``.
    """
    if ticket.is_empty:
        ticket.try_take()
        return None
    while True:
        data = ticket.try_take()
        if data is not None:
            return data
        if ticket.is_consumed:
            return None
        await _wait_for_on_ready(ticket.on_ready)


async def read_slice_async(
    sim: Simulation,
    field: FieldTargetName,
    axis: Axis = "z",
    index: int = 0,
    stride: int | tuple[int, int] | None = None,
) -> NDArray[np.float32]:
    """Asynchronously read a 2D field slice without blocking ``asyncio``."""
    return await sim.read_data(field=field, axis=axis, index=index, stride=stride)


async def read_field_async(
    sim: Simulation,
    field: FieldTargetName,
) -> NDArray[np.float32]:
    """Asynchronously read a full 3D field without blocking ``asyncio``."""
    return await sim.read_data(field=field)


async def stream_frames_async(streamer: FieldStreamer) -> AsyncIterator[StreamFrame]:
    """Yields completed :class:`StreamFrame`s from a :class:`FieldStreamer` inside ``asyncio``.

    Uses event-driven wakeups (``FieldStreamer.on_next_ready``) whenever frames are in flight,
    yielding frames until ``streamer.finish()`` has been called and all remaining in-flight and
    ready frames have been drained.
    """
    while True:
        frame = streamer.try_next()
        if frame is not None:
            yield frame
            continue
        if streamer.is_finished and streamer.in_flight == 0 and streamer.ready_count == 0:
            break
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[None] = loop.create_future()

        def _resolve() -> None:
            if not fut.done():
                fut.set_result(None)

        def _on_gpu_ready() -> None:
            try:
                loop.call_soon_threadsafe(_resolve)
            except RuntimeError:
                pass

        if streamer.on_next_ready(_on_gpu_ready):
            await fut
        else:
            # No frames are currently ready or in flight, and finish() has not been called yet.
            # Yield briefly so the producer coroutine can enqueue the next capture() or finish().
            await asyncio.sleep(0.001)


async def pump_window_until_closed(
    win: Window,
    fps: float = 60.0,
) -> None:
    """Keep pumping a :class:`Window` interactively inside an ``asyncio`` loop until closed."""
    interval = 1.0 / max(fps, 1.0)
    while win.poll(timeout_ms=0.0, redraw=False):
        await asyncio.sleep(interval)
