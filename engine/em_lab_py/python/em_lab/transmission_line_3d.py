"""PCB traces and differential pairs simulated in 3D, from a `LineConfig` to impedances and S-parameters.

`simulate(GpuContext(), LineConfig(...))` is the whole pipeline. To step the run
yourself, stream its fields or show it in a window, make a `TransmissionLineSimulation`: it exposes
the live `em_lab.ec_fdtd_3d.Simulation`.

For the impedance of a uniform line alone, `em_lab.transmission_line_2d` is faster. This module adds
dispersion, stitching vias and S-parameters. Etched copper has slanted sides here too. The copper has
the loss of its `copper_roughness_m`. Broadside traces must be right above each other, with one trace per layer.
`em_lab.line_design` has the config.
"""

from ._native.transmission_line_3d import (
    TransmissionLineResults,
    TransmissionLineSimulation,
    build,
    mesh,
    mesher,
    run_settings,
    simulate,
)

__all__ = [
    "TransmissionLineResults",
    "TransmissionLineSimulation",
    "build",
    "mesh",
    "mesher",
    "run_settings",
    "simulate",
]
