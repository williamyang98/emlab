"""Power on a board: a demo board against formulas, each step by itself, and a real board."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from em_lab import board_power
from em_lab.board_power import HeatConfig, HeatSource, Limits, Place, Port, PowerConfig, SeriesPart
from em_lab.electrothermal_25d import Drive, SceneSolver25d
from em_lab.pcb_import import PcbBoard

MM = 1e-3
PER_SQUARE = 1.0 / (5.8e7 * 35e-6)
OLIMEX = Path(__file__).resolve().parents[3] / "data/boards/olimex_esp32_poe_m2/gerbers"


def along_the_trace(amps: float = 1.0) -> PowerConfig:
    """Through the trace of the demo board, which changes layers at a via."""
    start, end = Place.spot((0.0, 0.0), 0), Place.spot((20 * MM, 2 * MM), 6)
    return PowerConfig.inject(amps, start, end, heat=None)


@pytest.fixture(scope="module")
def demo() -> PcbBoard:
    return PcbBoard.demo_4layer_single_ended()


@pytest.fixture(scope="module")
def olimex() -> PcbBoard:
    return PcbBoard.from_gerber_dir(OLIMEX)


def olimex_supply() -> PowerConfig:
    return PowerConfig([Port.supply(3.3, "L2.2", "C1.2"), Port.load(1.0, ["EXT1.2"], ["EXT1.3"])])


def test_a_trace_with_a_via_adds_up(demo: PcbBoard) -> None:
    results = board_power.solve(demo, along_the_trace())
    # The spots take half of their size off each end, and the pads of the via about as much as its bends add
    squares = (6.0 + math.sqrt(8.0) + 4.0 + 8.0 - 0.3 - 0.6) / 0.34
    barrel = (1.6 + 2 * 0.035 + 0.035) * MM / (5.8e7 * math.pi * 0.28 * MM * 0.02 * MM)
    assert results.resistance_ohm() == pytest.approx(squares * PER_SQUARE + barrel, rel=0.03)
    (via,) = results.vias
    assert via.current_a == pytest.approx(1.0) and via.temperature_c is None
    assert via.wall_share == 1.0, "a via is empty"
    assert results.heat is None and results.loads == []
    assert abs(results.balance().power_error) < 1e-6
    assert sum(copper.power_w for copper in results.copper_use()) == pytest.approx(results.copper_w, rel=1e-4)


def test_the_steps_by_hand_give_the_same(demo: PcbBoard) -> None:
    config = along_the_trace(2.0).replace(heat=HeatConfig(), limits=Limits(via_current_a=1.5))
    built = board_power.build(demo, config)
    mesh = board_power.mesher(config).mesh(built.scene)
    by_hand = board_power.measure(config, built, SceneSolver25d(mesh).solve(built.point))
    shortcut = board_power.solve(demo, config)

    assert by_hand.ports == shortcut.ports
    assert by_hand.vias == shortcut.vias
    assert by_hand.problems == shortcut.problems != []
    assert (by_hand.total_w, by_hand.headroom) == (shortcut.total_w, shortcut.headroom)
    for a, b in zip(by_hand.layers, shortcut.layers, strict=True):
        assert (a.layer, a.net) == (b.layer, b.net)
        assert np.array_equal(a.voltage_v, b.voltage_v, equal_nan=True)
        assert np.array_equal(a.current_density_a_m2, b.current_density_a_m2, equal_nan=True)
    assert by_hand.heat is not None and shortcut.heat is not None
    for c, d in zip(by_hand.heat.layers, shortcut.heat.layers, strict=True):
        assert np.array_equal(c.celsius, d.celsius, equal_nan=True)


def test_a_board_can_be_solved_with_a_changed_scene(demo: PcbBoard) -> None:
    config = along_the_trace()
    built = board_power.build(demo, config)
    as_it_is = board_power.solve(demo, config, scene=built)
    assert as_it_is.ports == board_power.solve(demo, config).ports

    (via,) = as_it_is.vias
    beside = (via.position_m[0] - 0.15 * MM, via.position_m[1])
    built.scene.add_barrel(built.scene.barrels[via.barrel].replace(center=beside))
    two = board_power.solve(demo, config, scene=built)
    assert sorted(via.drill is None for via in two.vias) == [False, True]
    assert sum(via.current_a for via in two.vias) == pytest.approx(1.0, rel=1e-3)
    assert two.resistance_ohm() < as_it_is.resistance_ohm()

    built.point = built.point.replace(drives={0: Drive.current(3.0)})
    assert board_power.solve(demo, config, scene=built).ports[0].current_a == 3.0
    finer = board_power.solve(demo, config, mesher=board_power.mesher(config).replace(current_cell_m=0.04 * MM))
    assert finer.network_size[0] > 4 * as_it_is.network_size[0]
    assert finer.resistance_ohm() == pytest.approx(as_it_is.resistance_ohm(), rel=0.02)


def test_the_mesh_is_there_before_the_result(demo: PcbBoard) -> None:
    config = along_the_trace().replace(heat=HeatConfig())
    mesh, results = board_power.mesh(demo, config), board_power.solve(demo, config)
    assert mesh.network_size == results.network_size
    for cells, solved in zip(mesh.layers, results.layers, strict=True):
        assert np.array_equal(cells.copper_share, solved.copper_share, equal_nan=True)
        assert not cells.resistors[0].current_a.any()
    assert mesh.heat is not None and results.heat is not None
    assert [sheet.layer for sheet in mesh.heat] == [layer.layer for layer in results.heat.layers] == [0, 2, 4, 6]
    assert mesh.gaps == []


def test_a_supply_on_a_real_board(olimex: PcbBoard) -> None:
    config = olimex_supply().replace(limits=Limits(drop_v=1 * MM))
    results = board_power.solve(olimex, config)
    supply, load = results.ports
    assert results.loads == [load]
    assert supply.voltage_v == pytest.approx(3.3) and supply.current_a == pytest.approx(1.0, rel=1e-5)
    assert load.feed is not None and load.minus is not None
    assert (load.plus.net, load.minus.net) == ("+3.3V", "GND")
    assert load.feed.lost_v == pytest.approx(3.3 - load.voltage_v, rel=1e-5)
    (problem,) = results.problems
    assert (problem.kind, problem.value, problem.limit) == ("load_drop", load.feed.lost_v, 1 * MM)
    assert "mV lost on the way to EXT1.2" in str(problem)
    balance = results.balance()
    assert abs(balance.power_error) < 1e-5
    assert balance.heat_error is not None and abs(balance.heat_error) < 1e-3


def test_configs_are_immutable_and_checked(olimex: PcbBoard) -> None:
    config = olimex_supply()
    assert config.ports[0].plus == [Place.pin("L2.2")] and config.ports[1].drive == Drive.current(-1.0)
    other = config.replace(
        parts=[SeriesPart("L1.1", "L1.2", 0.02)],
        heat=HeatConfig(to_air_w_m2k=(12.0, 6.0), sources=[HeatSource(Place.part("U1"), 0.3)]),
    )
    assert config.parts == [] and other.parts[0].resistance_ohm == 0.02
    assert other.heat is not None and other.heat.to_air_w_m2k == (12.0, 6.0)
    assert other.heat.sources[0].place.label == "U1"
    assert other.replace(parts=[], heat=HeatConfig()) == config

    with pytest.raises(ValueError, match="nothing is connected"):
        PowerConfig([])
    with pytest.raises(ValueError, match="cells and the plating"):
        config.replace(cell_m=0.0)
    with pytest.raises(ValueError, match="not at a whole part"):
        PowerConfig.inject(1.0, Place.part("U1"), "EXT1.2")
    with pytest.raises(TypeError, match="argument 'limits'"):
        config.replace(limits=3)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="'X9.1' isn't on any copper"):
        board_power.build(olimex, PowerConfig.inject(1.0, "X9.1", "EXT1.2"))


def test_a_scene_of_another_config_is_refused(demo: PcbBoard, olimex: PcbBoard) -> None:
    config = along_the_trace()
    built = board_power.build(demo, config)
    with pytest.raises(ValueError, match="other ports or parts"):
        board_power.solve(demo, olimex_supply(), scene=built)
    solution = SceneSolver25d(board_power.mesher(config).mesh(built.scene)).solve(built.point)
    built.scene.add_barrel(built.scene.barrels[0])
    with pytest.raises(ValueError, match="of another scene"):
        board_power.measure(config, built, solution)


def test_the_config_chooses_the_method(demo: PcbBoard) -> None:
    config = along_the_trace(2.0).replace(heat=HeatConfig())
    assert config.method is None
    direct = board_power.solve(demo, config.replace(method="direct"))
    multigrid = board_power.solve(demo, config.replace(method="multigrid"))
    for results, method in ((direct, "direct"), (multigrid, "multigrid")):
        assert results.current_solved_by is not None and results.current_solved_by.method == method
        assert results.heat_solved_by is not None and results.heat_solved_by.method == method
    assert multigrid.total_w == pytest.approx(direct.total_w, rel=1e-6)
    assert direct.heat is not None and multigrid.heat is not None
    assert multigrid.heat.hottest.celsius == pytest.approx(direct.heat.hottest.celsius, abs=1e-4)
    assert "method='direct'" in repr(config.replace(method="direct"))

    # The mesh says beforehand what an automatic choice leads to
    mesh = board_power.mesh(demo, config)
    assert mesh.current_unknowns is not None and mesh.heat_unknowns is not None
    larger = max(mesh.current_unknowns, mesh.heat_unknowns)
    mixed = board_power.solve(demo, config.replace(multigrid_from=larger))
    assert mixed.current_solved_by is not None and mixed.heat_solved_by is not None
    assert (mixed.current_solved_by.unknowns, mixed.heat_solved_by.unknowns) == (mesh.current_unknowns, mesh.heat_unknowns)
    for by in (mixed.current_solved_by, mixed.heat_solved_by):
        assert (by.method, by.multigrid_from) == ("multigrid" if by.unknowns >= larger else "direct", larger)
        assert ("at least" if by.unknowns >= larger else "fewer than") in by.reason
    with pytest.raises(ValueError, match="'direct', 'multigrid' or None"):
        config.replace(method="magic")  # type: ignore[arg-type]
