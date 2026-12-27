"""Impedance of PCB traces and differential pairs, from a `LineConfig` to a 2D electrostatic solve.

`solve(LineConfig(...))` covers microstrips, striplines, broadside traces, coplanar guards, solder mask and etched
traces. `em_lab.line_design` has the config.
"""

from ._native.transmission_line_2d import build, mesh, mesher, solve

__all__ = ["build", "mesh", "mesher", "solve"]
