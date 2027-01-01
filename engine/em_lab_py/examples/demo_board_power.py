"""The 3.3 V supply of a real board: what its loads get, what its vias carry, and how much more it could take.

Opens the Olimex ESP32-PoE from its Gerber files and solves the supply and ground planes on all four layers, on the CPU:

  - the voltage that gets to the processor and to the pin header, and where the rest is lost;
  - the busiest vias;
  - the temperature for a growing load, with one mesh for all of them;
  - what one more via beside the busiest one does, added to the scene and not to the board.

Run from the repository root (needs no GPU):
    python engine/em_lab_py/examples/demo_board_power.py
    python engine/em_lab_py/examples/demo_board_power.py --header-a 2.5
"""

from __future__ import annotations

import argparse
from pathlib import Path

from em_lab import board_power
from em_lab.board_power import Port, PowerConfig, PowerResults
from em_lab.electrothermal_25d import Drive, SceneSolver25d
from em_lab.pcb_import import PcbBoard

MM = 1e-3
BOARD = Path(__file__).resolve().parents[3] / "data/boards/olimex_esp32_poe_m2/gerbers"
HEADER = 2
"""The load on the pin header, in the list of the ports."""


def supply_with_loads(header_a: float) -> PowerConfig:
    processor_grounds = ["U6.1", "U6.15", "U6.38", "U6.39"]
    return PowerConfig(
        [
            Port.supply(3.3, "L2.2", "C1.2"),
            Port.load(0.5, "U6.2", processor_grounds),
            Port.load(header_a, "EXT1.2", "EXT1.3"),
        ]
    )


def report(results: PowerResults) -> None:
    print(f"{'':<10}{'gets':>10}{'lost on the way':>18}{'and back':>12}")
    for load in results.loads:
        assert load.feed is not None, "a load has a supply"
        lost = f"{1e3 * load.feed.lost_out_v:>15.1f} mV{1e3 * load.feed.lost_back_v:>9.1f} mV"
        print(f"{load.label:<10}{load.voltage_v:>8.3f} V{lost}")

    print("\nWhere the most power is lost")
    for copper in sorted(results.copper_use(), key=lambda copper: -copper.power_w)[:3]:
        print(f"  {copper.net} on row {copper.layer}: {1e3 * copper.power_w:.1f} mW")
    print(f"  all {len(results.vias)} vias: {1e3 * results.vias_w:.1f} mW")

    print("\nThe busiest vias")
    for via in results.vias[:3]:
        x, y = (1e3 * at for at in via.position_m)
        print(f"  {via.net:<6} at {x:5.1f}, {y:5.1f} mm: {via.current_a:.2f} A of {via.limit_a:.2f} A")
    for problem in results.problems:
        print(f"Over a limit: {problem}")


def grow(board: PcbBoard, config: PowerConfig) -> None:
    """More and more current at the header. The mesh is made once."""
    built = board_power.build(board, config)
    solver = SceneSolver25d(board_power.mesher(config).mesh(built.scene))
    print("\nMore current at the header")
    for amps in (1.0, 2.0, 4.0):
        built.point = built.point.replace(drives={**built.point.drives, HEADER: Drive.current(-amps)})
        results = board_power.measure(config, built, solver.solve(built.point))
        assert results.heat is not None, "the config has heat"
        busiest = results.vias[0]
        print(
            f"  {amps:.0f} A: {results.ports[HEADER].voltage_v:.3f} V, {results.heat.hottest.celsius:.0f} C,"
            f" busiest via at {busiest.current_a / busiest.limit_a:.0%} of its limit"
        )


def add_a_via(board: PcbBoard, config: PowerConfig, before: PowerResults) -> None:
    built = board_power.build(board, config)
    busiest = before.vias[0]
    x, y = busiest.position_m
    built.scene.add_barrel(built.scene.barrels[busiest.barrel].replace(center=(x + 0.6 * MM, y)))
    after = board_power.solve(board, config, scene=built)
    relieved = next(via for via in after.vias if via.barrel == busiest.barrel)
    print(f"\nWith one more via 0.6 mm beside the busiest: {busiest.current_a:.2f} A, then {relieved.current_a:.2f} A")


def main() -> None:
    parser = argparse.ArgumentParser(description="Power on the Olimex ESP32-PoE")
    parser.add_argument("--header-a", type=float, default=1.0, help="current of the load on the pin header (A)")
    args = parser.parse_args()

    board = PcbBoard.from_gerber_dir(BOARD)
    config = supply_with_loads(args.header_a)
    results = board_power.solve(board, config)
    report(results)
    grow(board, config)
    add_a_via(board, config, results)


if __name__ == "__main__":
    main()
