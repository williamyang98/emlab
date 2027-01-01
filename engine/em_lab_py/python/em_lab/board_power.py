"""What happens to a board when current flows through it: voltage drop, the current in the vias, power and temperature.

Say what is connected to which pins of a `em_lab.pcb_import.PcbBoard` in a `PowerConfig`: supplies with a voltage and loads with a
current. `solve(board, config)` gives everything else, and which limits are broken.

`build`, `mesher`, `mesh` and `measure` are its steps. The scene, the maps and the solver between them are those of
`em_lab.electrothermal_25d`.
"""

from ._native.board_power import (
    BoardScene,
    CopperUse,
    Feed,
    HeatConfig,
    HeatResults,
    HeatSource,
    Limits,
    PartResult,
    PinResult,
    Place,
    Port,
    PortResult,
    PowerBalance,
    PowerConfig,
    PowerMesh,
    PowerResults,
    Problem,
    SeriesPart,
    SideResult,
    ViaResult,
    build,
    measure,
    mesh,
    mesher,
    solve,
)

__all__ = [
    "BoardScene",
    "CopperUse",
    "Feed",
    "HeatConfig",
    "HeatResults",
    "HeatSource",
    "Limits",
    "PartResult",
    "PinResult",
    "Place",
    "Port",
    "PortResult",
    "PowerBalance",
    "PowerConfig",
    "PowerMesh",
    "PowerResults",
    "Problem",
    "SeriesPart",
    "SideResult",
    "ViaResult",
    "build",
    "measure",
    "mesh",
    "mesher",
    "solve",
]
