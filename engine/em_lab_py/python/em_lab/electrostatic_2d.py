"""2D electrostatic solver: potentials, capacitance matrices and quasi-TEM line parameters.

Declare a `ContinuousScene2d` in metres, mesh it with `Mesher2d`, then give the `DiscreteScene2d`
to `solve_tem` or a `SceneSolver`. `FactorizedSolver` takes plain arrays instead.

Runs on the CPU and releases the GIL, so `concurrent.futures.ThreadPoolExecutor` runs solves in
parallel and `asyncio.to_thread` keeps an event loop responsive.
"""

from ._native.electrostatic_2d import (
    CapacitanceMatrix,
    ContinuousScene2d,
    DiscreteScene2d,
    FactorizedSolver,
    Grid2d,
    Material2d,
    MeshReport2d,
    Mesher2d,
    SceneSolver,
    Shape2d,
    ShapeId,
    Solution2d,
    TemParameters,
    TemResults2d,
    solve_tem,
)

__all__ = [
    "CapacitanceMatrix",
    "ContinuousScene2d",
    "DiscreteScene2d",
    "FactorizedSolver",
    "Grid2d",
    "Material2d",
    "MeshReport2d",
    "Mesher2d",
    "SceneSolver",
    "Shape2d",
    "ShapeId",
    "Solution2d",
    "TemParameters",
    "TemResults2d",
    "solve_tem",
]
