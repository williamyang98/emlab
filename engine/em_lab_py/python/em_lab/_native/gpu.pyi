"""Type stubs for the compiled `em_lab._native.gpu`."""

from __future__ import annotations

from collections.abc import Callable, Generator
from types import TracebackType
from typing import Any


class GpuContext:
    """Shared headless WebGPU context (`Instance`, `Adapter`, `Device`, `Queue`, and pooled staging
    buffers) that can be reused across multiple `GpuStream`s, `Simulation`s, and renderers."""

    def __init__(
        self,
        strict_webgpu_limits: bool = False,
        staging_pool_mb: int | None = None,
    ) -> None:
        """`strict_webgpu_limits` asks for a device with no more than browser WebGPU guarantees, to
        test code that has to run there. `staging_pool_mb` caps the memory kept for reuse by
        readbacks."""
    def stream(self, label: str | None = None) -> GpuStream:
        """A new ordered command stream on this GPU. `label` names it in profiles."""
    def poll(self) -> None:
        """Non-blockingly polls the GPU device to advance submitted readbacks and events."""
    @property
    def max_storage_buffers_per_shader_stage(self) -> int: ...
    @property
    def strict_webgpu_limits(self) -> bool:
        """Whether the device has only the limits that browser WebGPU guarantees."""


class GpuEvent:
    """Non-blocking completion handle for submitted GPU work on a `GpuStream`.

    Directly awaitable in `asyncio` (`await event`) and deadlock-free (waiting or awaiting
    automatically flushes the originating `GpuStream` if still encoded).
    """

    @property
    def is_ready(self) -> bool:
        """Whether the GPU has reached this event."""
    def poll(self) -> bool:
        """Checks without blocking whether the GPU has reached this event."""
    def wait(self) -> None:
        """Blocks until the GPU reaches this event, submitting the stream first if needed. Releases
        the GIL."""
    def on_ready(self, callback: Callable[[], None]) -> None:
        """Calls `callback` once from a notifier thread when the event completes, or soon if it
        already has."""
    def __await__(self) -> Generator[Any, None, None]: ...


class GpuStream:
    """Persistent, cheaply cloneable ordered GPU command stream.

    Multiple components (`Simulation`, `RenderTarget`, `FieldStreamer`) can share clones of the
    same `GpuStream`; GPU execution order matches host call order automatically without manual
    barriers. Supports `with stream:` context-manager scoping that flushes on exit.
    """

    def clone(self) -> GpuStream:
        """Another handle to the same stream."""
    def context(self) -> GpuContext: ...
    def flush(self) -> None:
        """Submits the recorded commands to the GPU, without waiting for them."""
    def flush_with_event(self) -> GpuEvent:
        """Submits the recorded commands and returns an event for their completion."""
    def record_event(self) -> GpuEvent:
        """An event that completes when the GPU finishes the commands recorded so far."""
    def sync(self) -> None:
        """Submits the recorded commands and blocks until the GPU has finished them. Releases the
        GIL."""
    def set_auto_flush_threshold(self, ops: int | None = None) -> None:
        """Submits automatically after every `ops` operations, such as simulation steps. `None`
        leaves it to `flush` and to readbacks."""
    @property
    def auto_flush_threshold(self) -> int | None: ...
    def __enter__(self) -> GpuStream: ...
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None: ...
