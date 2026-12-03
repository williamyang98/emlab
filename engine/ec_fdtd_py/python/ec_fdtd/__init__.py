"""WebGPU-accelerated 3D Equivalent-Circuit FDTD solver with NumPy interop."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from . import rf
from .materials import MaterialEditor
from ._ec_fdtd import (
    AIR_EPSILON_R,
    COPPER_SIGMA,
    FR4_EPSILON_R,
    VACUUM_MU_R,
    DecayStopResult,
    PortProbe,
    Simulation,
    WgpuContext,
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
    "FR4_EPSILON_R",
    "VACUUM_MU_R",
    "DecayStopResult",
    "MaterialEditor",
    "PortProbe",
    "Simulation",
    "WgpuContext",
    "gaussian_pulse",
    "modulated_gaussian",
    "rf",
    "sine_wave",
]
