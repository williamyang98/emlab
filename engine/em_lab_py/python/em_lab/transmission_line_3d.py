"""PCB traces and differential pairs simulated in 3D, from a config to impedances and S-parameters.

`simulate(GpuContext(), TransmissionLineConfig(...))` is the whole pipeline. To step the run
yourself, stream its fields or show it in a window, make a `TransmissionLineSimulation`: it exposes
the live `em_lab.ec_fdtd_3d.Simulation`.

For the impedance of a uniform line alone, `em_lab.transmission_line_2d` is faster. This module adds
dispersion, stitching vias and S-parameters.
"""

from ._native.transmission_line_3d import (
    CoplanarGuard,
    GuardStitchingVias,
    TransmissionLineConfig,
    TransmissionLineResults,
    TransmissionLineSimulation,
    simulate,
)

__all__ = [
    "CoplanarGuard",
    "GuardStitchingVias",
    "TransmissionLineConfig",
    "TransmissionLineResults",
    "TransmissionLineSimulation",
    "simulate",
]
