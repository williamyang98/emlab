"""Impedance of PCB traces and differential pairs, from a config to a 2D electrostatic solve.

`solve(TransmissionLine2dConfig(...))` covers microstrips, striplines, broadside traces, coplanar
guards, solder mask and etched traces; `config.analytics()` is the textbook formula where there is one.
"""

from ._native.transmission_line_2d import CoplanarGuard2d, TransmissionLine2dConfig, solve

__all__ = ["CoplanarGuard2d", "TransmissionLine2dConfig", "solve"]
