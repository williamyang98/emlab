"""Current and heat in stacked sheets, against formulas and against the electrostatic solver."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math

import numpy as np
import pytest

from em_lab import electrostatic_2d
from em_lab.electrothermal_25d import (
    Barrel,
    Contact,
    ContinuousScene25d,
    Cooling,
    Drive,
    JoinedBy,
    Material25d,
    Mesher25d,
    OperatingPoint,
    PlanarShape,
    SceneSolver25d,
)
from em_lab.rf_math import EPSILON_0_SI

MM = 1e-3
THICKNESS = 35e-6
PER_SQUARE = 1.0 / (5.8e7 * THICKNESS)
"""Of a sheet at 20 °C, in ohms."""


def rect(x0: float, y0: float, x1: float, y1: float) -> PlanarShape:
    return PlanarShape.rect((x0 * MM, y0 * MM), (x1 * MM, y1 * MM))


def strip() -> tuple[ContinuousScene25d, int]:
    """20 mm long and 2 mm wide, with 18 mm between the contacts."""
    scene = ContinuousScene25d()
    sheet = scene.add_sheet("bar", THICKNESS)
    scene.add_shape(sheet, "net", rect(0, 0, 20, 2))
    ends = [Contact("net", (sheet, rect(x, 0, x + 1, 2))) for x in (0, 19)]
    return scene, scene.add_port("along", ends[0], ends[1])


def two_sheets() -> tuple[ContinuousScene25d, int, int]:
    """Two strips that overlap at a via, over a board with a warm part on it."""
    scene = ContinuousScene25d()
    fr4 = Material25d.fr4()
    top = scene.add_sheet("top", THICKNESS, fill=fr4)
    scene.add_dielectric("core", 1.5 * MM)
    bottom = scene.add_sheet("bottom", THICKNESS, fill=fr4)
    scene.outline = rect(-5, -5, 25, 7)
    scene.add_shape(top, "net", rect(0, 0, 12, 2))
    scene.add_shape(bottom, "net", rect(10, 0, 20, 2))
    scene.add_barrel(Barrel((11 * MM, 1 * MM), 0.3 * MM, 20e-6, (top, bottom), "net"))
    port = scene.add_port("along", Contact("net", (top, rect(0, 0, 1, 2))), Contact("net", [(bottom, rect(19, 0, 20, 2))]))
    return scene, port, scene.add_heat_source("chip", (top, rect(4, 3, 6, 5)))


def test_a_strip_is_as_long_as_its_squares() -> None:
    scene, port = strip()
    mesh = Mesher25d(current_cell_m=0.1 * MM, heat_cell_m=None).mesh(scene)
    solution = SceneSolver25d(mesh).solve(OperatingPoint(drives={port: Drive.current(2.0)}))
    assert solution.resistance_ohm(port) == pytest.approx(9 * PER_SQUARE, rel=1e-3)
    assert solution.ports[port].power_w == pytest.approx(solution.sheets_w, rel=1e-5)
    assert solution.temperatures is None

    (sheet,) = solution.sheets
    assert (sheet.layer, sheet.net) == (0, "net")
    grid = sheet.grid
    assert sheet.voltage_v.shape == (grid.ny, grid.nx) == (grid.y.size, grid.x.size)
    middle = grid.nearest((10 * MM, 1 * MM))
    assert grid.position(middle) == pytest.approx((grid.x[middle[1]], grid.y[middle[0]]))
    assert sheet.current_density_a_m2[middle] == pytest.approx(2.0 / (2 * MM * THICKNESS), rel=1e-3)

    # The same current goes through every column of resistors, and they lose all of the power
    along, across = sheet.resistors
    assert np.sum(along.current_a[:, middle[1]]) == pytest.approx(2.0, rel=1e-5)
    lost = sum(np.nansum(of.current_a.astype(float) ** 2 * of.resistance_ohm) for of in (along, across))
    assert lost == pytest.approx(solution.sheets_w, rel=1e-5)
    resistor = sheet.resistor(middle, "x")
    assert resistor is not None and resistor.width_m == pytest.approx(2 * MM, rel=1e-3)
    assert resistor.power_w == pytest.approx(resistor.drop_v * resistor.current_a)

    assert sheet.joined_by((0, 0)) == sheet.joined_by((5, 5)) != sheet.joined_by(middle)
    joined = sheet.joined_by((0, 0))
    assert isinstance(joined, JoinedBy) and (joined.kind, joined.index, joined.side) == ("port", port, "plus")
    assert sheet.is_joined[0, 0] and not sheet.is_joined[middle]


def test_current_between_two_spots_matches_the_electrostatic_solver() -> None:
    """Current in a sheet follows the same equation as the field between two conductors: `R = ohm per square * epsilon / C`. The
    other solver has its own mesher, its own cells and its own code."""
    size, spots, radius = (20 * MM, 12 * MM), [(6 * MM, 5 * MM), (15 * MM, 8 * MM)], 1 * MM
    scene = ContinuousScene25d()
    sheet = scene.add_sheet("plane", THICKNESS)
    scene.add_shape(sheet, "net", PlanarShape.rect((0, 0), size))
    a, b = (Contact("net", (sheet, PlanarShape.circle(spot, radius))) for spot in spots)
    port = scene.add_port("across", a, b)
    mesh = Mesher25d(current_cell_m=0.05 * MM, heat_cell_m=None).mesh(scene)
    ohms = SceneSolver25d(mesh).solve(OperatingPoint(drives={port: Drive.voltage(1.0)})).resistance_ohm(port)

    section = electrostatic_2d.ContinuousScene2d()
    section.add_dielectric(electrostatic_2d.Material2d.air(), electrostatic_2d.Shape2d.rect((0, 0), size))
    for name, spot in zip("ab", spots):
        section.add_conductor(name, electrostatic_2d.Shape2d.circle(spot, radius))
    discrete, _ = electrostatic_2d.Mesher2d().max_cell(0.05 * MM).mesh(section)
    farads_per_m = electrostatic_2d.SceneSolver(discrete).capacitance_matrix("a").matrix[0, 0]
    assert ohms == pytest.approx(PER_SQUARE * EPSILON_0_SI / farads_per_m, rel=1e-3)


def test_the_heat_of_a_part_gets_to_the_air() -> None:
    scene, _, chip = two_sheets()
    mesh = Mesher25d().mesh(scene)
    point = OperatingPoint(heat_w={chip: 0.5}, cooling=Cooling(30.0, (10.0, 5.0)))
    temperatures = SceneSolver25d(mesh).solve(point).temperatures
    assert temperatures is not None and temperatures.is_settled
    assert sum(temperatures.to_air_w) == pytest.approx(0.5, rel=1e-5)
    assert temperatures.hottest.layer == 0
    x, y = temperatures.hottest.position_m
    assert 4 * MM < x < 6 * MM and 3 * MM < y < 5 * MM

    top, bottom = temperatures.layers
    sheets = mesh.heat_sheets()
    assert [sheet.layer for sheet in sheets] == [top.layer, bottom.layer] == [0, 2]
    assert np.array_equal(sheets[0].is_there, np.isfinite(top.celsius))
    assert np.nanmax(top.celsius) == pytest.approx(temperatures.hottest.celsius, abs=1e-3)
    # What doesn't leave at the top goes down, through the board or through the via
    assert top.below is not None and bottom.below is None
    _, _, down = sheets[0].heat_w(top.celsius, top.below)
    (via,), at = scene.barrels, top.grid.nearest((11 * MM, 1 * MM))
    assert sheets[0].joined_by(at) == sheets[1].joined_by(at) == 0
    through_via = 0.5 - temperatures.to_air_w[0] - np.nansum(down)
    w_per_k = via.material.heat_w_mk[0] * via.section_m2 / scene.distance_m(0, 2)
    # It loses some to the dielectric on its way, so more than that gets into it
    assert w_per_k * (top.celsius[at] - bottom.celsius[at]) < through_via < 0.1
    assert not np.isfinite(sheets[0].heat_w(top.celsius)[2]).any()
    # However NumPy stores them
    again = sheets[0].heat_w(np.asfortranarray(top.celsius), top.below.astype(np.float64))
    assert np.array_equal(again[2], down, equal_nan=True)


def test_warm_copper_resists_more_and_one_solver_has_many_points() -> None:
    scene, port, _ = two_sheets()
    solver = SceneSolver25d(Mesher25d().mesh(scene))

    def ohms(amps: float, cooling: Cooling | None = None) -> float:
        return solver.solve(OperatingPoint(drives={port: Drive.current(amps)}, cooling=cooling)).resistance_ohm(port)

    cold = ohms(1.0)
    warm = ohms(3.0, Cooling())
    assert ohms(3.0) == pytest.approx(cold, rel=1e-9)
    assert 1.02 * cold < warm < 1.5 * cold
    with ThreadPoolExecutor() as pool:  # they take turns
        assert list(pool.map(ohms, [1.0, 2.0, 4.0])) == pytest.approx([cold] * 3, rel=1e-9)


def test_a_barrel_is_one_resistor() -> None:
    scene, port, _ = two_sheets()
    solution = SceneSolver25d(Mesher25d().mesh(scene)).solve(OperatingPoint(drives={port: Drive.current(1.0)}))
    (barrel,), (state,) = scene.barrels, solution.barrels
    assert barrel.section_m2 == pytest.approx(math.pi * (0.28 * MM) * 20e-6)
    assert state is not None and state.current_a == pytest.approx(1.0)
    (stretch,) = state.stretches
    assert stretch.layers == (0, 2)
    assert stretch.resistance_ohm == pytest.approx(scene.distance_m(0, 2) / (5.8e7 * barrel.section_m2))


def test_a_barrel_can_be_filled() -> None:
    scene, _, _ = two_sheets()
    (empty,) = scene.barrels
    assert empty.fill == [] and empty.inner_section_m2 == pytest.approx(math.pi / 4 * (0.26 * MM) ** 2)
    filled = empty.replace(fill=[(Material25d.solder(), empty.inner_section_m2)])
    assert scene.add_barrel(filled) == 1
    assert scene.barrels[1] == filled and scene.barrels[1].fill[0][0] == Material25d.solder()
    scene.add_barrel(empty.replace(fill=[(Material25d.brass(), 2 * empty.inner_section_m2)]))
    with pytest.raises(ValueError, match="no room"):
        Mesher25d().mesh(scene)


def test_a_scene_can_be_read_and_changed() -> None:
    scene, port, _ = two_sheets()
    assert scene.nets == ["net"]
    assert [layer.name for layer in scene.layers] == ["top", "core", "bottom"]
    assert scene.layers[1].conductor is None and scene.layers[1].fill == Material25d.fr4()
    (op,) = scene.layers[0].ops
    assert (op.net, op.is_removed, op.shape) == ("net", False, rect(0, 0, 12, 2))
    assert scene.ports[port].plus == [Contact("net", (0, rect(0, 0, 1, 2)))]
    (barrel,) = scene.barrels
    moved = barrel.replace(center=(10.5 * MM, 1 * MM))
    assert moved != barrel and moved.replace(center=barrel.center) == barrel
    slot = barrel.replace(ends=((10 * MM, 1 * MM), (11 * MM, 1 * MM))).replace(center=(0.0, 0.0))
    assert np.allclose(slot.ends, [(-0.5 * MM, 0.0), (0.5 * MM, 0.0)])

    copy = scene.copy()
    assert copy == scene
    assert copy.add_barrel(moved) == 1
    copy.remove_shape(0, PlanarShape.circle((6 * MM, 1 * MM), 0.5 * MM))
    assert copy != scene and len(scene.barrels) == 1 and copy.layers[0].ops[-1].is_removed


def test_a_narrow_gap_is_found() -> None:
    scene, _ = strip()
    scene.remove_shape(0, rect(5, 1.02, 15, 1.09))
    (gap, *_) = Mesher25d().bridged_gaps(scene)
    assert gap.length_m == pytest.approx(10 * MM, rel=0.1)
    assert Mesher25d(current_cell_m=0.04 * MM).bridged_gaps(scene) == []


def test_what_makes_no_sense_is_refused() -> None:
    scene, port = strip()
    shape = rect(0, 0, 1, 1)
    with pytest.raises(ValueError, match="unknown net 'other'"):
        scene.add_port("p", Contact("other", (0, shape)))
    with pytest.raises(IndexError, match="layer 7"):
        scene.add_shape(7, "net", shape)
    with pytest.raises(ValueError, match="three or more"):
        PlanarShape.polygon([(0, 0), (1, 1)])
    with pytest.raises(ValueError, match="isn't negative"):
        PlanarShape.circle((0, 0), -1.0)
    with pytest.raises(TypeError, match="unexpected keyword argument 'cells'"):
        Mesher25d(cells=3)  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="cells need a size"):
        Mesher25d(current_cell_m=0.0).mesh(scene)

    solver = SceneSolver25d(Mesher25d(heat_cell_m=None).mesh(scene))
    with pytest.raises(ValueError, match="port that isn't in the scene"):
        solver.solve(OperatingPoint(drives={port + 1: Drive.current(1.0)}))
    with pytest.raises(ValueError, match="without cells for the temperature"):
        solver.solve(OperatingPoint(cooling=Cooling()))
    solution = solver.solve(OperatingPoint(drives={port: Drive.current(1.0)}))
    with pytest.raises(IndexError):
        solution.resistance_ohm(1)
    with pytest.raises(IndexError):
        solution.sheets[0].joined_by((0, 10**6))
    sheet = Mesher25d().mesh(two_sheets()[0]).heat_sheets()[0]
    with pytest.raises(ValueError, match="need the shape"):
        sheet.heat_w(np.zeros((2, 2)))

    empty = ContinuousScene25d()
    with pytest.raises(ValueError, match="no sheet"):
        empty.validate()


def test_all_methods_solve_a_mesh_alike() -> None:
    scene, port, chip = two_sheets()
    mesh = Mesher25d().mesh(scene)
    point = OperatingPoint(drives={port: Drive.current(2.0)}, heat_w={chip: 0.2}, cooling=Cooling(25.0))
    direct = SceneSolver25d(mesh, method="direct").solve(point)
    multigrid = SceneSolver25d(mesh, method="multigrid").solve(point)
    for solution, method in ((direct, "direct"), (multigrid, "multigrid")):
        assert solution.current_solved_by is not None and solution.current_solved_by.method == method
        assert solution.heat_solved_by is not None and solution.heat_solved_by.method == method
    apart = direct.differences(multigrid)
    assert apart.voltage_v < 1e-6 * direct.ports[port].voltage_v
    assert apart.current_a < 1e-5
    assert apart.celsius is not None and apart.celsius < 1e-4

    # A network as small as this one is factorised, unless someone chooses
    automatic = SceneSolver25d(mesh)
    assert automatic.method is None
    assert automatic.multigrid_from == 100_000
    by = automatic.solve(point).current_solved_by
    assert by is not None and (by.method, by.multigrid_from) == ("direct", 100_000)
    by = SceneSolver25d(mesh, multigrid_from=10).solve(point).current_solved_by
    assert by is not None and by.method == "multigrid"
    with pytest.raises(ValueError, match="'direct', 'multigrid' or None"):
        SceneSolver25d(mesh, method="magic")  # type: ignore[arg-type]
    cold = SceneSolver25d(mesh).solve(OperatingPoint(drives={port: Drive.current(2.0)}))
    with pytest.raises(ValueError, match="different"):
        direct.differences(cold)
