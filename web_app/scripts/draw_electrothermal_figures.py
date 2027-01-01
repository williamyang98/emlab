"""Draws the figures of the design doc on the electrothermal solver.

Run it again when the solver changes, with `em_lab` built (see `CONTRIBUTING.md`):

    python web_app/scripts/draw_electrothermal_figures.py

`cells.svg` has the network that the mesher makes. `multigrid.svg` follows the error within one step of multigrid, which
the solver doesn't give out. So it is worked out here, with the same rules as `engine/multigrid/src/levels.rs`.
"""

from __future__ import annotations

from collections.abc import Sequence
import math

import numpy as np

from em_lab.electrothermal_25d import Barrel, Contact, ContinuousScene25d, Material25d, Mesher25d, PlanarShape, SheetMap

from svg_figures import AMBER, BLUE, FAINT, FULL_WIDTH, GRAY, MUTED, RED, STRONG, Reals, line, png, rgb, text, write

FOLDER = "electrothermal_25d"
MM = 1e-3
CELL_M = 0.1 * MM
SHEET_M = 35e-6

# The cells


def sheet_of(shape: PlanarShape, pads: Sequence[PlanarShape], barrel: Barrel | None = None) -> SheetMap:
    """The network of some copper with a port between two pads."""
    scene = ContinuousScene25d()
    scene.add_net("net")
    layer = scene.add_sheet("top", SHEET_M)
    if barrel is not None:
        scene.add_dielectric("core", 0.2 * MM)
        scene.add_sheet("bottom", SHEET_M)
        scene.add_barrel(barrel)
    scene.add_shape(layer, "net", shape)
    plus, minus = (Contact("net", [(layer, pad)]) for pad in pads)
    scene.add_port("port", plus, minus)
    return Mesher25d(current_cell_m=CELL_M, heat_cell_m=None).mesh(scene).sheets_at_rest()[0]


class Window:
    """Some of the cells, drawn from `x` and `y` on. Their nodes are in their middles."""

    def __init__(self, sheet: SheetMap, x: float, y: float, first: tuple[int, int], count: tuple[int, int], cell: float) -> None:
        self.sheet, self.x, self.y, self.first, self.count, self.cell = sheet, x, y, first, count, cell

    def place(self, i: float, j: float) -> tuple[float, float]:
        """Of a node, with y up."""
        return self.x + (i - self.first[0] + 0.5) * self.cell, self.y + (self.count[1] - 0.5 - j + self.first[1]) * self.cell

    def of_metres(self, p: tuple[float, float]) -> tuple[float, float]:
        origin = self.sheet.grid.origin
        return self.place((p[0] - origin[0]) / CELL_M, (p[1] - origin[1]) / CELL_M)

    def grid(self) -> list[str]:
        width, height = (count * self.cell for count in self.count)
        parts = [line(self.x + i * self.cell, self.y, self.x + i * self.cell, self.y + height) for i in range(self.count[0] + 1)]
        parts += [line(self.x, self.y + j * self.cell, self.x + width, self.y + j * self.cell) for j in range(self.count[1] + 1)]
        return parts

    def resistors(self) -> list[str]:
        """As thick as they conduct, compared with one between two whole cells."""
        whole_ohm = 1.0 / (Material25d.copper().conductivity_s_m * SHEET_M)
        joined = self.sheet.is_joined
        lines, nodes = [], set()
        for axis, resistors in enumerate(self.sheet.resistors):
            for j in range(self.first[1], self.first[1] + self.count[1] - axis):
                for i in range(self.first[0], self.first[0] + self.count[0] - (1 - axis)):
                    ohm = float(resistors.resistance_ohm[j, i])
                    after = (j + axis, i + 1 - axis)
                    if not math.isfinite(ohm) or (joined[j, i] and joined[after]):
                        continue
                    nodes |= {(j, i), after}
                    (x1, y1), (x2, y2) = self.place(i, j), self.place(after[1], after[0])
                    lines.append(line(x1, y1, x2, y2, color=BLUE, width=round(7.0 * whole_ohm / ohm, 2)))
        for j, i in sorted(nodes):
            x, y = self.place(i, j)
            color = AMBER if joined[j, i] else STRONG
            lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.2" style="fill:{color}"/>')
        return lines

    def clipped(self, name: str, parts: Sequence[str]) -> str:
        width, height = (count * self.cell for count in self.count)
        shape = f'<rect x="{self.x:.1f}" y="{self.y:.1f}" width="{width:.1f}" height="{height:.1f}"/>'
        return f'<clipPath id="{name}">{shape}</clipPath><g clip-path="url(#{name})">{"".join(parts)}</g>'


def draw_cells() -> None:
    cell, top, count = 40.0, 64.0, (9, 6)
    parts = []

    # A trace that no side of a cell is parallel to
    a, b, width_m = (0.0, 0.0), (4.0 * MM, 1.6 * MM), 0.27 * MM
    length = math.hypot(b[0] - a[0], b[1] - a[1])
    along = ((b[0] - a[0]) / length, (b[1] - a[1]) / length)
    pads = [PlanarShape.circle(p, 0.1 * MM) for p in (a, b)]
    sheet = sheet_of(PlanarShape.trace(a, b, width_m), pads)
    window = Window(sheet, 0.0, top, (18, 8), count, cell)
    corners = [
        (p[0] - side * along[1] * width_m / 2, p[1] + side * along[0] * width_m / 2)
        for p, side in ((a, 1), (b, 1), (b, -1), (a, -1))
    ]
    outline = " ".join(f"{x:.1f},{y:.1f}" for x, y in map(window.of_metres, corners))
    copper = f'<polygon points="{outline}" fill="{AMBER}" fill-opacity="0.25"/>'
    parts += [text(0, 18, "The edge of a trace", color=STRONG, bold=True)]
    parts += [text(0, 38, "Less copper on a side, less conductance", size=13)]
    parts += [window.clipped("electrothermal-cells-0", [copper, *window.grid(), *window.resistors()])]

    # A via in a plane
    right = FULL_WIDTH - count[0] * cell
    diameter_m = 0.3 * MM
    plane = PlanarShape.rect((0.0, 0.0), (4.0 * MM, 3.0 * MM))
    corner = [PlanarShape.circle((x, 0.3 * MM), 0.1 * MM) for x in (0.3 * MM, 3.7 * MM)]
    node = (15, 20)
    center = sheet_of(plane, corner).grid.position(node)
    sheet = sheet_of(plane, corner, Barrel(center, diameter_m, 20e-6, (0, 2), "net"))
    window = Window(sheet, right, top, (node[1] - 4, node[0] - 2), count, cell)
    x, y = window.of_metres(center)
    size = [side * cell for side in count]
    copper = f'<rect x="{right:.1f}" y="{top:.1f}" width="{size[0]:.1f}" height="{size[1]:.1f}" fill="{AMBER}" fill-opacity="0.25"/>'
    rim = f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{0.5 * diameter_m / CELL_M * cell:.1f}" fill="none" stroke-width="2" style="stroke:{AMBER}"/>'
    parts += [text(right, 18, "A via in a plane", color=STRONG, bold=True)]
    parts += [text(right, 38, "Its nodes are one, and current spreads from its rim", size=13)]
    parts += [window.clipped("electrothermal-cells-1", [copper, *window.grid(), *window.resistors(), rim])]
    label = "The cells at the edge of a slanted trace and around a via, with resistors that are thicker the better they conduct"
    write(FOLDER, "cells", top + size[1] + 2, label, parts)


# One step of multigrid


def network(copper: np.ndarray) -> tuple[Reals, np.ndarray]:
    """The matrix of a sheet with a conductance of 1 between all cells of copper that touch, and the unknown of each."""
    index = np.where(copper, np.cumsum(copper).reshape(copper.shape) - 1, -1)
    matrix = np.zeros((int(copper.sum()),) * 2)
    for a, b in ((index[:, :-1], index[:, 1:]), (index[:-1], index[1:])):
        for i, j in zip(a[(a >= 0) & (b >= 0)], b[(a >= 0) & (b >= 0)]):
            matrix[i, i] += 1.0
            matrix[j, j] += 1.0
            matrix[i, j] -= 1.0
            matrix[j, i] -= 1.0
    return matrix, index


def groups_of(matrix: Reals) -> np.ndarray:
    """Puts each unknown in a group with those next to it, as `group` does."""
    beside = [np.flatnonzero((row != 0.0) & (np.arange(len(row)) != k)) for k, row in enumerate(matrix)]
    group = np.full(len(matrix), -1)
    for k, others in enumerate(beside):
        if group[k] < 0 and (group[others] < 0).all():
            group[[k, *others]] = group.max() + 1
    first = group.copy()
    for k in np.flatnonzero(first < 0).tolist():
        group[k] = next(first[other] for other in beside[k] if first[other] >= 0)
    return group


def draw_multigrid() -> None:
    copper = np.ones((40, 40), dtype=bool)
    copper[18:21, :27] = False
    matrix, index = network(copper)
    matrix[index[2, 2], index[2, 2]] += 1.0  # the way to zero
    count = len(matrix)

    # As in `coarsen` and `cycle`
    weights = 1.8 / np.abs(matrix).sum(axis=1)
    group = groups_of(matrix)
    alone = np.eye(group.max() + 1)[group]
    from_next = alone - (2.0 / 3.0) * (matrix @ alone) / np.diag(matrix)[:, None]
    smaller = from_next.T @ matrix @ from_next

    def averaged(error: Reals, rounds: int) -> Reals:
        for _ in range(rounds):
            error = error - weights * (matrix @ error)
        return error

    # Smooth and rough, as what a guess is off by
    down, across = np.nonzero(copper)
    smooth = np.where(down < 19.5, 1.0, -1.0) * (0.35 + 0.65 * (1.0 - across / 39.0))
    start = 0.6 * smooth + 0.4 * np.random.default_rng(1).uniform(-1.0, 1.0, count)
    once = averaged(start, 1)
    corrected = once - from_next @ np.linalg.solve(smaller, from_next.T @ (matrix @ once))
    step = averaged(corrected, 1)
    shown = [
        ("At first", "Rough and smooth", start),
        ("2 rounds of averaging", "Less of the rough part", averaged(start, 2)),
        ("20 rounds", "The smooth part is still there", averaged(start, 20)),
        ("With a smaller network", f"{len(smaller)} unknowns, not {count:,}", step),
    ]

    size, top = 172.0, 52.0
    gap = (FULL_WIDTH - 4 * size) / 3
    parts = []
    for k, (title, words, error) in enumerate(shown):
        x = k * (size + gap)
        picture = np.zeros((*copper.shape, 4))
        tint = np.minimum(np.abs(error), 1.0)[:, None]
        gray = 0.14 * (1.0 - tint)
        picture[copper, :3] = (tint * np.where(error[:, None] < 0.0, rgb(BLUE), rgb(RED)) + gray * rgb(GRAY)) / (tint + gray)
        picture[copper, 3] = 255.0 * (tint + gray)[:, 0]
        parts.append(text(x, 16, title, color=STRONG, bold=True, size=13))
        parts.append(text(x, 36, words, size=12))
        parts.append(
            f'<image x="{x:.1f}" y="{top:.1f}" width="{size:.1f}" height="{size:.1f}" '
            f'style="image-rendering:pixelated" href="{png(picture)}"/>'
        )
        parts.append(f'<rect x="{x:.1f}" y="{top:.1f}" width="{size:.1f}" height="{size:.1f}" fill="none" style="stroke:{FAINT}"/>')
        rms = math.sqrt(float(np.mean(error**2)))
        parts.append(text(x, top + size + 20, f"{100.0 * rms:.0f} % off on average", color=MUTED, size=13))
        print(f"{title}: {rms:.3f}")
    label = "The error of a guess at first, after two and after twenty rounds of averaging, and after two with the smaller network between them"
    write(FOLDER, "multigrid", top + size + 28, label, parts)


if __name__ == "__main__":
    draw_cells()
    draw_multigrid()
