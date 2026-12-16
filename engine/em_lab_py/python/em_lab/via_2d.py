"""Vias as 2D electrostatic cross-sections.

- `ViaTop2dConfig` is a slice across one via or a differential pair, with ground vias or a plane
  around it. `solve` gives its impedance as a line running through the board.
- `ViaSide2dConfig` is a whole via through a `PcbStackup`, with its pads and antipads. `solve`
  gives its total capacitance and inductance.
"""

from ._native.via_2d import (
    AntipadPlane2d,
    CoaxAnalytics,
    StitchingCage2d,
    ViaCopperSpec,
    ViaSide2dConfig,
    ViaSide2dResults,
    ViaTop2dConfig,
    solve,
)

__all__ = [
    "AntipadPlane2d",
    "CoaxAnalytics",
    "StitchingCage2d",
    "ViaCopperSpec",
    "ViaSide2dConfig",
    "ViaSide2dResults",
    "ViaTop2dConfig",
    "solve",
]
