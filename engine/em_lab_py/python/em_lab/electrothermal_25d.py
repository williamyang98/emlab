"""Direct current and heat in stacked thin sheets of copper that vias join, on the CPU.

Draw a `ContinuousScene25d` in metres, mesh it with a `Mesher25d`, and solve the two networks that come out with a
`SceneSolver25d`. An `OperatingPoint` says what voltage or current each port has, and how the scene is cooled. Warmer copper
resists more, so the solver goes on until the current and the temperature agree.

Every mesh can be solved by a factorisation or by multigrid, with the same results. Without a `method`, `SceneSolver25d` goes by
how large the mesh is.

It knows no boards, pins or limits. For a board, start from `em_lab.board_power`.
"""

from ._native.electrothermal_25d import (
    Barrel,
    BarrelState,
    BridgedGap,
    Contact,
    ContinuousScene25d,
    Cooling,
    Differences,
    DiscreteScene25d,
    Drive,
    Grid,
    HeatSheet,
    HeatSource,
    Hottest,
    JoinedBy,
    Layer,
    Material25d,
    Mesher25d,
    OperatingPoint,
    PlanarShape,
    Port,
    PortState,
    Resistor,
    Resistors,
    SceneSolver25d,
    SeriesResistor,
    SheetMap,
    SheetOp,
    SideState,
    Solution25d,
    SolvedBy,
    Stretch,
    TemperatureMap,
    Temperatures,
)

__all__ = [
    "Barrel",
    "BarrelState",
    "BridgedGap",
    "Contact",
    "ContinuousScene25d",
    "Cooling",
    "Differences",
    "DiscreteScene25d",
    "Drive",
    "Grid",
    "HeatSheet",
    "HeatSource",
    "Hottest",
    "JoinedBy",
    "Layer",
    "Material25d",
    "Mesher25d",
    "OperatingPoint",
    "PlanarShape",
    "Port",
    "PortState",
    "Resistor",
    "Resistors",
    "SceneSolver25d",
    "SeriesResistor",
    "SheetMap",
    "SheetOp",
    "SideState",
    "Solution25d",
    "SolvedBy",
    "Stretch",
    "TemperatureMap",
    "Temperatures",
]
