"""Impedance and loss of PCB traces and differential pairs, from a `LineConfig` to a 2D electrostatic solve.

`solve(LineConfig(...))` covers microstrips, striplines, broadside traces, coplanar guards, solder mask and etched
traces. `loss` then says how much a signal loses on the way. `em_lab.line_design` has the config.
"""

from ._native.transmission_line_2d import LineLoss, build, loss, mesh, mesher, solve

__all__ = ["LineLoss", "build", "loss", "mesh", "mesher", "solve"]
