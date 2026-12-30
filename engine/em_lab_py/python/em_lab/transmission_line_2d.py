"""Impedance and loss of PCB traces and differential pairs, from a `LineConfig` to a 2D electrostatic solve.

`solve(LineConfig(...))` covers microstrips, striplines, broadside traces, coplanar guards, solder mask and etched
traces. `loss` then says how much a signal loses on the way. `em_lab.line_design` has the config.

For hatched planes, `solve` also asks `em_lab.planar_mom` what their openings change. `planar` and `with_hatches` are
its steps, and the `hatch` of its results has the charge and the current from above.
"""

from ._native.transmission_line_2d import (
    LineLoss,
    build,
    loss,
    mesh,
    mesher,
    planar,
    solve,
    with_hatches,
)

__all__ = [
    "LineLoss",
    "build",
    "loss",
    "mesh",
    "mesher",
    "planar",
    "solve",
    "with_hatches",
]
