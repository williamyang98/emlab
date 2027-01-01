"""How warm a trace on a test board of IPC-2152 gets.

`engine/electrothermal_25d_scenarios` compares many more with its charts, on the Tests page and in `cargo test`. This is one of
them, to see that a scene from Python gives the same. Where the numbers are from is in `web_app/docs/validation/power.md`.
"""

from __future__ import annotations

import pytest

from em_lab.electrothermal_25d import (
    Contact,
    ContinuousScene25d,
    Cooling,
    Drive,
    Material25d,
    Mesher25d,
    OperatingPoint,
    PlanarShape,
    SceneSolver25d,
)

MM = 1e-3
MIL = 25.4e-6
BOARD_M = (365.7 * MM, 50.8 * MM)
# As measured for IPC-2152 along the board, and with the ratio of FR-4 through it
POLYIMIDE = Material25d.insulator("polyimide", 0.333, 0.543)


def rise_between_tabs_k(width_m: float, copper_m: float, amps: float) -> float:
    """From how much the resistance of the middle 6 inches goes up, as it is measured."""
    (length, height), y = BOARD_M, BOARD_M[1] / 2
    scene = ContinuousScene25d()
    top = scene.add_sheet("top", copper_m)
    # The solver gives each sheet the dielectric next to it, so empty sheets cut this thick one into slices
    for part in (1, 2, 4, 8):
        scene.add_dielectric("laminate", 1.79 * MM * part / 15, POLYIMIDE)
        scene.add_sheet("empty", 1e-6, fill=POLYIMIDE)
    scene.outline = PlanarShape.rect((0, 0), (length, height))

    start, end = length / 2 - 152.4 * MM, length / 2 + 152.4 * MM
    scene.add_shape(top, "trace", PlanarShape.rect((start, y - width_m / 2), (end, y + width_m / 2)))
    pads = [PlanarShape.circle((x, y), 2.5 * MM) for x in (start, end)]
    for pad in pads:
        scene.add_shape(top, "trace", pad)
    port = scene.add_port("supply", *(Contact("trace", (top, pad)) for pad in pads))
    solver = SceneSolver25d(Mesher25d(current_cell_m=0.25 * MM, heat_cell_m=0.5 * MM).mesh(scene))

    def ohms(cooling: Cooling | None) -> float:
        solution = solver.solve(OperatingPoint(drives={port: Drive.current(amps)}, cooling=cooling))
        sheet = next(sheet for sheet in solution.sheets if sheet.layer == top)
        high, low = (
            float(sheet.voltage_v[sheet.grid.nearest((length / 2 + side * 76.2 * MM, y))]) for side in (-1, 1)
        )
        return (high - low) / amps

    # Without cooling, everything is at 20 °C
    return (ohms(Cooling(20.0, 10.0)) / ohms(None) - 1.0) / Material25d.copper().resistance_per_k


def test_a_trace_is_as_warm_as_in_the_charts_of_ipc_2152() -> None:
    width_mil, copper_mil, rise_k = 100.0, 2.7, 20.0
    # The formula that Brooks and Adam fitted to the charts for 2 and 3 oz on the outside of a board
    amps = (rise_k / 215.3 * width_mil**1.15 * copper_mil) ** 0.5
    assert rise_between_tabs_k(width_mil * MIL, copper_mil * MIL, amps) == pytest.approx(rise_k, rel=0.15)
