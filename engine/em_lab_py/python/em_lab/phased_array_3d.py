"""Planar microstrip patch arrays simulated in 3D, from a config to radiation patterns.

`simulate(GpuContext(), PhasedArrayConfig(...))` is the whole pipeline. To steer the beam while it
runs, stream its fields or show it in a window, make a `PhasedArraySimulation`: it exposes the live
`em_lab.ec_fdtd_3d.Simulation`.
"""

from ._native.phased_array_3d import (
    DEFAULT_RAMP_CYCLES,
    DEFAULT_TOTAL_CYCLES,
    PhasedArrayConfig,
    PhasedArrayResults,
    PhasedArraySimulation,
    simulate,
)

__all__ = [
    "DEFAULT_RAMP_CYCLES",
    "DEFAULT_TOTAL_CYCLES",
    "PhasedArrayConfig",
    "PhasedArrayResults",
    "PhasedArraySimulation",
    "simulate",
]
