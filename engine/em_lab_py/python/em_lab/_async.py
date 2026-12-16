"""Event-driven asyncio support behind `await` on GPU events, probe tickets and readbacks.

The compiled classes call the `_await_*` functions here by name.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any, Protocol, TypeVar

from ._native.gpu import GpuEvent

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
    """Powers ``await ticket`` on probe tickets.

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
