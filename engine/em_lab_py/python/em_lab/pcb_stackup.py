"""The layers of a printed circuit board, for `em_lab.transmission_line_2d`, `em_lab.via_25d`, and `em_lab.via_3d`."""

from ._native.pcb_stackup import (
    COPPER_CONDUCTIVITY_S_M,
    COPPER_OZ_M,
    DIELECTRIC_EPSILON_R,
    DIELECTRIC_LOSS_TANGENT,
    DielectricSummary,
    PcbStackup,
    StackupLayer,
)

__all__ = [
    "COPPER_CONDUCTIVITY_S_M",
    "COPPER_OZ_M",
    "DIELECTRIC_EPSILON_R",
    "DIELECTRIC_LOSS_TANGENT",
    "DielectricSummary",
    "PcbStackup",
    "StackupLayer",
]
