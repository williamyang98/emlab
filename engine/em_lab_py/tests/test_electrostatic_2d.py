"""`em_lab.electrostatic_2d`: scenes, meshing and solving against exact capacitors and lines."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math

import numpy as np
import pytest

from em_lab.electrostatic_2d import (
    ContinuousScene2d,
    DiscreteScene2d,
    FactorizedSolver,
    Grid2d,
    Material2d,
    Mesher2d,
    SceneSolver,
    Shape2d,
    solve_tem,
)
from em_lab.rf_math import C0_SI, EPSILON_0_SI, ETA_0_SI

MM = 1e-3


def _parallel_plates(epsilon_r: float) -> DiscreteScene2d:
    """Plates 4 mm wide and 1 mm apart, filling the grid so that nothing fringes."""
    scene = ContinuousScene2d()
    scene.add_dielectric(
        Material2d.dielectric("fill", epsilon_r), Shape2d.rect((0.0, 0.0), (4 * MM, 1 * MM))
    )
    scene.add_conductor("gnd", Shape2d.segment((0.0, 0.0), (4 * MM, 0.0)))
    scene.add_conductor("sig", Shape2d.segment((0.0, 1 * MM), (4 * MM, 1 * MM)))
    discrete, report = Mesher2d().max_cell(0.25 * MM).mesh(scene)
    assert report.warnings == []
    assert report.net_node_counts == {"gnd": 17, "sig": 17}
    return discrete


def test_parallel_plates_match_the_exact_capacitor() -> None:
    discrete = _parallel_plates(4.0)
    grid = discrete.grid
    assert (grid.nx, grid.ny) == (16, 4)
    assert discrete.eps_r.shape == (4, 16)
    np.testing.assert_array_equal(discrete.eps_r, 4.0)
    assert discrete.nets == ["gnd", "sig"]
    np.testing.assert_array_equal(discrete.net_mask("sig"), discrete.node_net == 1)
    assert discrete.net_mask("sig").sum() == 17

    solver = SceneSolver(discrete)
    solution = solver.solve_nets({"sig": 2.0})
    ramp = np.tile(2.0 / MM * grid.y_lines[:, None], 17)
    np.testing.assert_allclose(solution.voltage, ramp, atol=1e-12)
    np.testing.assert_allclose(solution.ex, np.zeros((5, 16)), atol=1e-9)
    np.testing.assert_allclose(solution.ey, np.full((4, 17), -2.0 / MM), rtol=1e-12)
    assert solution.max_residual() < 1e-10

    capacitance = 4.0 * EPSILON_0_SI * 4.0
    charge = solution.conductor_charge(discrete.net_mask("sig"))
    assert charge == pytest.approx(2.0 * capacitance, rel=1e-9)
    assert solution.node_charge.sum() == pytest.approx(0.0, abs=1e-9 * charge)
    assert solution.field_energy() == pytest.approx(0.5 * capacitance * 2.0**2, rel=1e-9)

    matrix = solver.capacitance_matrix("gnd")
    assert (matrix.nets, matrix.reference) == (["sig"], "gnd")
    np.testing.assert_allclose(matrix.matrix, [[capacitance]], rtol=1e-9)
    both = solver.capacitance_matrix()
    assert (both.nets, both.reference) == (["gnd", "sig"], None)
    np.testing.assert_allclose(both.matrix, capacitance * np.array([[1, -1], [-1, 1]]), rtol=1e-9)


def test_solve_tem_matches_the_exact_parallel_plate_line() -> None:
    tem = solve_tem(_parallel_plates(4.0), "gnd")
    assert tem.z0_ohms == pytest.approx(ETA_0_SI / 4.0 / math.sqrt(4.0), rel=1e-6)
    assert tem.eps_eff == pytest.approx(4.0, rel=1e-9)
    assert tem.z_diff_ohms is None and tem.coupling_k is None
    assert tem.modes.odd is None and tem.modes.differential is None
    line = tem.modes.single
    assert line is not None and line.z0_ohms == tem.z0_ohms
    assert line.delay_s_per_m == pytest.approx(math.sqrt(4.0) / C0_SI, rel=1e-9)
    assert line.inductance_h_per_m == pytest.approx(tem.inductance[0, 0], rel=1e-9)
    assert line.capacitance_f_per_m == pytest.approx(tem.capacitance.matrix[0, 0], rel=1e-9)
    lc = tem.inductance @ tem.capacitance_vacuum.matrix
    np.testing.assert_allclose(lc, [[1.0 / C0_SI**2]], rtol=1e-9)


def test_cylindrical_scene_matches_the_exact_coaxial_capacitor() -> None:
    a, b, length = 0.5 * MM, 2.0 * MM, 3.0 * MM
    scene = ContinuousScene2d("cylindrical")
    scene.add_conductor("inner", Shape2d.rect((0.0, 0.0), (a, length)))
    scene.add_conductor("outer", Shape2d.segment((b, 0.0), (b, length)))
    mesher = Mesher2d().max_cell(0.5 * MM).max_step(((a, 0.0), (b, length)), "r", 0.02 * MM)
    discrete, _ = mesher.mesh(scene)
    capacitance = SceneSolver(discrete).capacitance_matrix("outer")
    assert capacitance.coord_system == "cylindrical"
    exact = 2.0 * math.pi * EPSILON_0_SI * length / math.log(b / a)
    assert capacitance.matrix[0, 0] == pytest.approx(exact, rel=1e-3)
    with pytest.raises(ValueError, match="cartesian"):
        solve_tem(discrete, "outer")


def test_scene_is_painted_in_order_and_queried_by_point_and_id() -> None:
    scene = ContinuousScene2d()
    board = scene.add_dielectric(Material2d.fr4(), Shape2d.rect((-2 * MM, 0.0), (2 * MM, 1 * MM)))
    scene.remove_dielectric(Material2d.fr4(), Shape2d.circle((1 * MM, 0.5 * MM), 0.2 * MM))
    scene.add_conductor("plane", Shape2d.rect((-2 * MM, -0.1 * MM), (2 * MM, 0.0)))
    scene.remove_conductor("plane", Shape2d.circle((0.0, 0.0), 0.5 * MM))
    trace = scene.add_conductor("sig", Shape2d.trapezoid(0.0, 1 * MM, 1.1 * MM, 1 * MM, 0.8 * MM))
    scene.label(trace, "trace")

    assert scene.nets == ["plane", "sig"]
    assert scene.epsilon_r_at((0.0, 0.5 * MM)) == 4.4
    assert scene.epsilon_r_at((1 * MM, 0.5 * MM)) == 1.0
    assert scene.net_at((1 * MM, -0.05 * MM)) == "plane"
    assert scene.net_at((0.0, -0.05 * MM)) is None
    assert scene.net_at((0.0, 1.05 * MM)) == "sig"
    assert scene.label_of(trace) == "trace" and scene.label_of(board) is None
    assert scene.shape_ids()[0] == board and len({*scene.shape_ids()}) == 5
    shape = scene.shape(trace)
    assert shape is not None
    np.testing.assert_allclose(shape.aabb, ((-0.5 * MM, 1 * MM), (0.5 * MM, 1.1 * MM)))
    # The cutout reaches below the plane, and counts
    np.testing.assert_allclose(scene.bounds(), ((-2 * MM, -0.5 * MM), (2 * MM, 1.1 * MM)))

    copy = scene.copy()
    copy.add_net("other")
    assert scene.nets == ["plane", "sig"]


def test_mesher_is_immutable_and_refines_shapes_and_boxes() -> None:
    scene = ContinuousScene2d()
    square = np.array([[0, 0], [1, 0], [1, 1], [0, 1]]) * MM
    wire = scene.add_conductor("wire", Shape2d.polygon(square))
    base = Mesher2d().max_cell(0.5 * MM).padding(2 * MM)
    fine = base.refine(wire, 0.05 * MM).outer_boundary(("neumann", "neumann", 0.0, "ghost_zero"))
    assert base == Mesher2d().max_cell(0.5 * MM).padding(2 * MM) and fine != base
    (coarse, coarse_report), (refined, report) = base.mesh(scene), fine.mesh(scene)
    assert report.num_cells > 4 * coarse_report.num_cells
    assert report.min_dx <= 0.05 * MM * (1 + 1e-9) and report.max_dx <= 0.5 * MM * (1 + 1e-9)
    ratios = refined.grid.dx[1:] / refined.grid.dx[:-1]
    assert np.maximum(ratios, 1 / ratios).max() < 1.3 + 1e-6

    again, _ = Mesher2d().mesh_onto(scene, coarse.grid)
    np.testing.assert_array_equal(again.node_net, coarse.node_net)
    boxed, boxed_report = base.min_cells(((0.0, 0.0), (MM, MM)), "y", 30).mesh(scene)
    assert boxed_report.ny > coarse_report.ny and boxed_report.nx == coarse_report.nx
    assert boxed.grid != coarse.grid


def test_factorized_solver_takes_arrays_and_reuses_the_factorisation() -> None:
    grid = Grid2d(np.full(8, 1 * MM), [0.5 * MM, 1 * MM, 1.5 * MM], origin=(-4 * MM, 0.0))
    np.testing.assert_allclose(grid.x_lines, np.linspace(-4 * MM, 4 * MM, 9), atol=1e-15)
    eps_r = np.ones((3, 8))
    eps_r[1] = 2.0
    forcing = np.full((4, 9), np.nan)
    forcing[0], forcing[-1] = 0.0, 1.0
    solver = FactorizedSolver(grid, eps_r, forcing)

    # Three layers in series: the voltage across each is proportional to thickness / eps_r
    expected = np.array([0.0, 0.2, 0.4, 1.0])
    np.testing.assert_allclose(solver.solve().voltage, np.tile(expected[:, None], 9), atol=1e-12)
    doubled = solver.solve(2.0 * forcing)
    np.testing.assert_allclose(doubled.voltage[:, 4], 2.0 * expected, atol=1e-12)

    # The edge of the grid can hold a voltage by itself, and one number fills eps_r
    free = np.full((4, 9), np.nan)
    edges = FactorizedSolver(grid, 1.0, free, outer_boundary=("neumann", "neumann", 0.0, 3.0))
    np.testing.assert_allclose(edges.solve().voltage[:, 4], [0.0, 0.5, 1.5, 3.0], atol=1e-12)

    with pytest.raises(ValueError, match="mask"):
        solver.solve(np.zeros((4, 9)))
    with pytest.raises(ValueError, match="forcing has shape"):
        FactorizedSolver(grid, 1.0, np.zeros((3, 8)))
    with pytest.raises(ValueError, match="eps_r has shape"):
        FactorizedSolver(grid, np.ones((8, 3)), forcing)
    with pytest.raises(ValueError, match="singular"):
        FactorizedSolver(grid, 1.0, free)


def test_one_solver_can_be_shared_between_threads() -> None:
    solver = SceneSolver(_parallel_plates(2.0))
    with ThreadPoolExecutor(4) as pool:
        solutions = pool.map(lambda v: solver.solve_nets({"sig": v}), [1.0, 2.0, 3.0, 4.0])
    for volts, solution in enumerate(solutions, start=1):
        assert solution.voltage.max() == pytest.approx(volts)


def test_invalid_arguments_raise() -> None:
    scene = ContinuousScene2d()
    with pytest.raises(ValueError, match="unknown net 'gnd'"):
        scene.remove_conductor("gnd", Shape2d.circle((0.0, 0.0), MM))
    with pytest.raises(ValueError, match="no shapes"):
        Mesher2d().mesh(scene)
    with pytest.raises(ValueError, match="min < max"):
        Shape2d.rect((0.0, 0.0), (0.0, MM))
    with pytest.raises(ValueError, match="pairs"):
        Shape2d.polygon([[0.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="coordinate system"):
        ContinuousScene2d("polar")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="axis 'w'"):
        Mesher2d().padding_axis("w", 0.0, 0.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="outer boundary 'open'"):
        Mesher2d().outer_boundary("open")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="ghost_zero"):
        Mesher2d().outer_boundary(None)  # type: ignore[arg-type]

    solver = SceneSolver(_parallel_plates(1.0))
    with pytest.raises(ValueError, match="unknown net 'sgi'"):
        solver.solve_nets({"sgi": 1.0})
    with pytest.raises(ValueError, match="finite"):
        solver.solve_nets({"sig": math.nan})
    with pytest.raises(ValueError, match="mask has shape"):
        solver.solve_nets({}).conductor_charge(np.zeros((2, 2), dtype=bool))
