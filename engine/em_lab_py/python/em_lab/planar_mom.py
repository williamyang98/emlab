"""What hatched planes do to a line: a planar method of moments, on the CPU.

A `PlanarLine` is the line and its board as flat sheets, seen from above. `hatch_effect` solves one period of the hatch
for the charge and the current, and says how the capacitance, the inductance and the loss differ from those over solid
planes. Its `pictures` are the charge and the current themselves.

For a line on a board, start from `em_lab.transmission_line_2d.planar`, or leave all of it to
`em_lab.transmission_line_2d.solve`.
"""

from ._native.planar_mom import (
    HatchEffect,
    HatchPictures,
    ModePictures,
    ModeFactors,
    PlanarHatch,
    PlanarLayer,
    PlanarLine,
    PlanarSolve,
    SheetPicture,
    Strip,
)

__all__ = [
    "HatchEffect",
    "HatchPictures",
    "ModePictures",
    "ModeFactors",
    "PlanarHatch",
    "PlanarLayer",
    "PlanarLine",
    "PlanarSolve",
    "SheetPicture",
    "Strip",
]
