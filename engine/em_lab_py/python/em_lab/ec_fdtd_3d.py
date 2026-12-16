"""3D Equivalent-Circuit FDTD solver on the GPU.

Declare a `ContinuousScene` in metres, mesh it with `Mesher`, bake the `DiscreteScene` into a
`Simulation` on a `GpuStream`, then step it and read its probes, ports and fields.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

from ._native.ec_fdtd_3d import (
    AIR_EPSILON_R,
    COPPER_SIGMA,
    DEFAULT_COURANT_NUMBER,
    DEFAULT_PROBE_BATCH_SIZE,
    DEFAULT_PROBE_RING_SLOTS,
    FR4_EPSILON_R,
    VACUUM_MU_R,
    ArrayReadback,
    ContinuousScene,
    DiscreteScene,
    FacePhasors,
    FarFieldResult,
    FarFieldTicket,
    FieldData,
    FieldStreamer,
    LumpedPort,
    Material,
    MeshGrid,
    MeshReport,
    Mesher,
    NtffProbeHandle,
    NtffProbeSpec,
    NtffSurfaceData,
    NtffTicket,
    PortProbe,
    ProbeHandle,
    ProbeSpec,
    ProbeTicket,
    ReadSpec,
    ScaledProbe,
    SceneId,
    Shape,
    Simulation,
    SourceHandle,
    StreamFrame,
    StreamFrameReadback,
    VectorProbeHandle,
    VectorProbeSpec,
    VectorProbeTicket,
    WriteSpec,
)

__all__ = [
    "AIR_EPSILON_R",
    "COPPER_SIGMA",
    "DEFAULT_COURANT_NUMBER",
    "DEFAULT_PROBE_BATCH_SIZE",
    "DEFAULT_PROBE_RING_SLOTS",
    "FR4_EPSILON_R",
    "VACUUM_MU_R",
    "ArrayReadback",
    "ContinuousScene",
    "DiscreteScene",
    "FacePhasors",
    "FarFieldResult",
    "FarFieldTicket",
    "FieldData",
    "FieldStreamer",
    "LumpedPort",
    "Material",
    "MeshGrid",
    "MeshReport",
    "Mesher",
    "NtffProbeHandle",
    "NtffProbeSpec",
    "NtffSurfaceData",
    "NtffTicket",
    "PortProbe",
    "ProbeHandle",
    "ProbeSpec",
    "ProbeTicket",
    "ReadSpec",
    "ScaledProbe",
    "SceneId",
    "Shape",
    "Simulation",
    "SourceHandle",
    "StreamFrame",
    "StreamFrameReadback",
    "VectorProbeHandle",
    "VectorProbeSpec",
    "VectorProbeTicket",
    "WriteSpec",
    "stream_frames_async",
]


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
