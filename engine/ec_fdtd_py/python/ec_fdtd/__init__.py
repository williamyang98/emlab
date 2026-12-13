"""WebGPU-accelerated 3D Equivalent-Circuit FDTD solver with NumPy interop."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from . import rf
from .async_helpers import (
    pump_window_until_closed,
    stream_frames_async,
)
from ._ec_fdtd import (
    AIR_EPSILON_R,
    COPPER_SIGMA,
    DEFAULT_COURANT_NUMBER,
    DEFAULT_PROBE_BATCH_SIZE,
    DEFAULT_PROBE_RING_SLOTS,
    FR4_EPSILON_R,
    VACUUM_MU_R,
    ArrayReadback,
    Camera3D,
    ContinuousScene,
    FacePhasors,
    FarFieldResult,
    FarFieldTicket,
    FieldData,
    FieldStreamer,
    GpuContext,
    GpuEvent,
    GpuStream,
    ImageReadback,
    LobeRenderer,
    LumpedPort,
    Material,
    MeshGrid,
    Mesher,
    MeshReport,
    NtffProbeHandle,
    NtffProbeSpec,
    NtffSurfaceData,
    NtffTicket,
    OverlayRenderer,
    PortProbe,
    ProbeHandle,
    ProbeSpec,
    ProbeTicket,
    ProfileSession,
    ReadSpec,
    RenderTarget,
    DiscreteScene,
    ScaledProbe,
    SceneId,
    Shape,
    Simulation,
    SliceRenderer,
    SourceHandle,
    StreamFrame,
    StreamFrameReadback,
    VectorProbeHandle,
    VectorProbeSpec,
    VectorProbeTicket,
    VolumeRenderer,
    Window,
    WriteSpec,
    profile_session,
)


def gaussian_pulse(
    num_steps: int,
    t0: float = 20.0,
    spread: float = 6.0,
    amplitude: float = 1.0,
) -> NDArray[np.float32]:
    """Generate a 1D Gaussian pulse waveform of shape `(num_steps,)`."""
    t = np.arange(num_steps, dtype=np.float32)
    pulse = amplitude * np.exp(-0.5 * ((t - t0) / spread) ** 2)
    return np.asarray(pulse, dtype=np.float32)


def modulated_gaussian(
    num_steps: int,
    period_steps: float = 16.0,
    t0: float = 24.0,
    spread: float = 8.0,
    amplitude: float = 1.0,
) -> NDArray[np.float32]:
    """Generate a sine-modulated Gaussian pulse of shape `(num_steps,)`."""
    t = np.arange(num_steps, dtype=np.float32)
    env = np.exp(-0.5 * ((t - t0) / spread) ** 2)
    carrier = np.sin(2.0 * np.pi * (t - t0) / period_steps)
    return np.asarray(amplitude * env * carrier, dtype=np.float32)


def sine_wave(
    num_steps: int,
    period_steps: float = 20.0,
    amplitude: float = 1.0,
    phase: float = 0.0,
) -> NDArray[np.float32]:
    """Generate a continuous sine wave of shape `(num_steps,)`."""
    t = np.arange(num_steps, dtype=np.float32)
    return np.asarray(amplitude * np.sin(2.0 * np.pi * t / period_steps + phase), dtype=np.float32)


__all__ = [
    "AIR_EPSILON_R",
    "COPPER_SIGMA",
    "DEFAULT_COURANT_NUMBER",
    "DEFAULT_PROBE_BATCH_SIZE",
    "DEFAULT_PROBE_RING_SLOTS",
    "FR4_EPSILON_R",
    "VACUUM_MU_R",
    "ArrayReadback",
    "Camera3D",
    "ContinuousScene",
    "FacePhasors",
    "FarFieldResult",
    "FarFieldTicket",
    "FieldData",
    "FieldStreamer",
    "GpuContext",
    "GpuEvent",
    "GpuStream",
    "ImageReadback",
    "LobeRenderer",
    "LumpedPort",
    "Material",
    "MeshGrid",
    "MeshReport",
    "Mesher",
    "NtffProbeHandle",
    "NtffProbeSpec",
    "NtffSurfaceData",
    "NtffTicket",
    "OverlayRenderer",
    "PortProbe",
    "ProbeHandle",
    "ProbeSpec",
    "ProbeTicket",
    "ProfileSession",
    "ReadSpec",
    "RenderTarget",
    "DiscreteScene",
    "ScaledProbe",
    "SceneId",
    "Shape",
    "Simulation",
    "SliceRenderer",
    "SourceHandle",
    "StreamFrame",
    "StreamFrameReadback",
    "VectorProbeHandle",
    "VectorProbeSpec",
    "VectorProbeTicket",
    "VolumeRenderer",
    "Window",
    "WriteSpec",
    "gaussian_pulse",
    "modulated_gaussian",
    "profile_session",
    "pump_window_until_closed",
    "rf",
    "sine_wave",
    "stream_frames_async",
]
