"""Vias between microstrips simulated in 3D, from a config to TDR, impedance and S-parameters.

`simulate(GpuContext(), ViaConfig(...))` is the whole pipeline. To step the run yourself, stream its
fields or show it in a window, make a `Via3dSimulation`: it exposes the live
`em_lab.ec_fdtd_3d.Simulation`. `optimise` finds dimensions that match the via and its traces to an
impedance.

`em_lab.via_25d` solves a via with the fast 2.5D hybrid solver, which is much faster. This module adds the
pads, the antipads and the traces that lead to it, and lets you lay out what a fab can build: the
drill span, backdrilling, ground pour with a stitching fence, and return vias placed clear of the
traces.
"""

from ._native.via_3d import (
    Backdrill,
    CoplanarPour,
    FeedSolution,
    GroundVia,
    ReturnViaRing,
    StitchingFence,
    ViaConfig,
    Via3dResults,
    Via3dSimulation,
    ViaLayer,
    ViaStub,
    optimise,
    simulate,
)

__all__ = [
    "Backdrill",
    "CoplanarPour",
    "FeedSolution",
    "GroundVia",
    "ReturnViaRing",
    "StitchingFence",
    "ViaConfig",
    "Via3dResults",
    "Via3dSimulation",
    "ViaLayer",
    "ViaStub",
    "optimise",
    "simulate",
]
