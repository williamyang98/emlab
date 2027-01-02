"""CPU and GPU accelerated electromagnetic solvers with NumPy interop.

- `em_lab.gpu`: the GPU context and command streams the GPU solvers share.
- `em_lab.ec_fdtd_3d`: the 3D EC-FDTD solver.
- `em_lab.electrostatic_2d`: the 2D electrostatic solver, on the CPU.
- `em_lab.electrothermal_25d`: direct current and heat in stacked sheets of copper, on the CPU.
- `em_lab.planar_mom`: what hatched planes do to a line, with a planar method of moments on the CPU.
- `em_lab.line_design`: a PCB trace or differential pair, for its 2D and 3D solvers.
- `em_lab.transmission_line_2d`, `em_lab.via_25d`: PCB lines and vias solved with fast 2D / 2.5D solvers.
- `em_lab.transmission_line_3d`, `em_lab.via_3d`: PCB lines and vias simulated in 3D from a config.
- `em_lab.antenna_3d`, `em_lab.phased_array_3d`: antennas on a board and patch arrays, simulated in 3D from a config.
- `em_lab.pcb_import`: canonical 2D-vector PCB board IR and fast 2D/2.5D trace impedance profiling.
- `em_lab.board_power`: voltage drop, current in the vias and temperature of an imported board.
- `em_lab.pcb_stackup`: the layers of a board, for the line and via designs.
- `em_lab.rf_math`: analytical RF and antenna formulas, pulses, TDR and S-parameters.
- `em_lab.profiler`: records CPU scopes and GPU passes, as tables or a Chrome trace.
- `em_lab.ui`: offscreen renderers and the native window. Import it explicitly: a headless build
  does not have it.
"""

from . import (
    antenna_3d,
    board_power,
    ec_fdtd_3d,
    electrostatic_2d,
    electrothermal_25d,
    gpu,
    line_design,
    pcb_import,
    pcb_stackup,
    phased_array_3d,
    planar_mom,
    profiler,
    rf_math,
    transmission_line_2d,
    transmission_line_3d,
    via_25d,
    via_3d,
)
from ._native import VERSION as __version__

__all__ = [
    "antenna_3d",
    "board_power",
    "ec_fdtd_3d",
    "electrostatic_2d",
    "electrothermal_25d",
    "gpu",
    "line_design",
    "pcb_import",
    "pcb_stackup",
    "phased_array_3d",
    "planar_mom",
    "profiler",
    "rf_math",
    "transmission_line_2d",
    "transmission_line_3d",
    "via_25d",
    "via_3d",
]
