"""The design of a PCB trace or differential pair, for the 2D and the 3D solver.

A `LineConfig` is the stackup, the copper on it, and how each solver is to solve it. Give the same one to
`em_lab.transmission_line_2d.solve` and `em_lab.transmission_line_3d.simulate`. `config.analytics()` is the textbook
formula where there is one.
"""

from ._native.line_design import (
    CoplanarGuard,
    GuardStitchingVias,
    LineConfig,
    PlaneHatch,
    Settings2d,
    Settings3d,
)

__all__ = ["CoplanarGuard", "GuardStitchingVias", "LineConfig", "PlaneHatch", "Settings2d", "Settings3d"]
