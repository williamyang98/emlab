"""Vias between microstrips simulated in 3D, from a config to TDR, impedance and S-parameters.

`simulate(GpuContext(), ViaConfig(...))` is the whole pipeline. To step the run yourself, stream its
fields or show it in a window, make a `ViaSimulation`: it exposes the live
`em_lab.ec_fdtd_3d.Simulation`.

`em_lab.via_2d` solves a via's cross-sections in 2D, which is much faster. This module adds the
pads, the antipads and the traces that lead to it.
"""

from ._native.via_3d import StitchingCage, ViaConfig, ViaResults, ViaSimulation, simulate

__all__ = ["StitchingCage", "ViaConfig", "ViaResults", "ViaSimulation", "simulate"]
