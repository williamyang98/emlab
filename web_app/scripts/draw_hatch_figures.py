"""Draws the figures of the design doc on hatched planes, from what the solver gives for its example.

Run it again when the solver changes, with `em_lab` built (see `CONTRIBUTING.md`):

    python web_app/scripts/draw_hatch_figures.py

The doc includes the SVGs, so that their text follows the theme of the page. Pictures of cells are
see-through where there is no copper, which works on a light and on a dark page.
"""

from __future__ import annotations

import base64
from collections.abc import Iterable, Sequence
import math
from pathlib import Path
import struct
import zlib

import numpy as np
from numpy.typing import NDArray

from em_lab import transmission_line_2d
from em_lab.line_design import LineConfig, PlaneHatch
from em_lab.pcb_stackup import PcbStackup, StackupLayer
from em_lab.transmission_line_2d import PlanarSolve

Reals = NDArray[np.float64]

OUTPUT = Path(__file__).resolve().parents[1] / "docs" / "svgs" / "hatched_planes"
MM = 1e-3
EPSILON_0 = 8.8541878128e-12

#: The example of the doc: a microstrip on FR-4, and its hatch.
WIDTH_M = 0.34 * MM
HEIGHT_M = 0.2 * MM
EPSILON_R = 4.4
HATCH = PlaneHatch(0.2 * MM, 0.6 * MM)

FULL_WIDTH = 760
GRAY, BLUE, RED, AMBER = "#8a8f98", "#3b82f6", "#e5484d", "#d08700"
STRONG, MUTED, FAINT = "var(--vp-c-text-1)", "var(--vp-c-text-2)", "var(--vp-c-divider)"
#: How strongly copper without any charge or current shows.
COPPER_ALPHA = 0.22


def example() -> tuple[LineConfig, LineConfig]:
    """The line with a solid plane, and with a hatched one."""
    layers = [
        StackupLayer.signal("Signal", 5e-6),
        StackupLayer.dielectric("Substrate", HEIGHT_M, EPSILON_R),
        StackupLayer.plane("GND", 5e-6),
    ]
    solid = LineConfig(stackup=PcbStackup(layers), width_m=WIDTH_M)
    return solid, solid.replace(hatch_below=HATCH)


# What the solver found


def voltage_errors(solve: PlanarSolve, round_: int) -> tuple[Reals, float]:
    """How far the voltage of the plane is off after a round, and the worst of all copper."""
    plane, trace = solve.sheets
    of_plane = plane.voltage_v[round_].astype(float)
    of_trace = trace.voltage_v[round_].astype(float) - 1.0
    on_copper = np.concatenate([of_plane[plane.copper > 0.99], of_trace[trace.copper > 0.99]])
    return of_plane, float(np.abs(on_copper).max())


def flow_lines(solve: PlanarSolve, count: int) -> list[Reals]:
    """How far across the line `count` lines of current are, at each cell along it (metres)."""
    stream = solve.sheets[0].stream_a[-1].astype(float)
    if np.any(np.diff(stream, axis=1) > 1e-6):
        raise ValueError("the current of the plane flows both ways, so its lines need a real contour")
    across = middles(solve)
    levels = (np.arange(count) + 0.5) / count - 0.5
    return [np.array([np.interp(-level, -column, across) for column in stream]) for level in levels]


def middles(solve: PlanarSolve) -> Reals:
    """Where the middle of each cell across the line is (metres)."""
    count = solve.sheets[0].copper.shape[1]
    return ((np.arange(count) + 0.5) / count - 0.5) * solve.width_m


# Drawing


def rgb(color: str) -> Reals:
    return np.array([int(color[i : i + 2], 16) for i in (1, 3, 5)], dtype=float)


def cell_colors(copper: Reals, parts: Reals, below: str, above: str) -> Reals:
    """RGBA of cells in gray copper, tinted by `parts` from -1 (`below`) to 1 (`above`)."""
    tint = np.clip(np.abs(parts), 0.0, 1.0) * copper
    base = COPPER_ALPHA * copper * (1.0 - tint)
    alpha = tint + base
    color = np.where(parts[..., None] < 0.0, rgb(below), rgb(above))
    mixed = tint[..., None] * color + base[..., None] * rgb(GRAY)
    mixed = mixed / np.maximum(alpha, 1e-9)[..., None]
    return np.concatenate([mixed, 255.0 * alpha[..., None]], axis=-1)


def png(rgba: Reals) -> str:
    """A data URL with a pixel for each cell."""
    height, width, _ = rgba.shape
    rows = np.rint(rgba).astype(np.uint8)
    raw = b"".join(b"\0" + row.tobytes() for row in rows)

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    data = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(data).decode()


def text(x: float, y: float, words: str, *, color: str = MUTED, anchor: str = "start", size: int = 14, bold: bool = False) -> str:
    weight = ' font-weight="600"' if bold else ""
    return f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" font-size="{size}"{weight} style="fill:{color}">{words}</text>'


def line(x1: float, y1: float, x2: float, y2: float, *, color: str = FAINT, width: float = 1.0, dash: str = "") -> str:
    dashes = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke-width="{width}"{dashes} style="stroke:{color}"/>'
    )


def path(points: Iterable[tuple[float, float]], color: str, width: float = 1.5) -> str:
    steps = "L".join(f"{x:.1f} {y:.1f}" for x, y in points)
    return f'<path d="M{steps}" fill="none" stroke-width="{width}" stroke-linejoin="round" style="stroke:{color}"/>'


def arrow(x1: float, y1: float, x2: float, y2: float, *, dash: str = "") -> str:
    """An arrow that is level or upright."""
    length = math.hypot(x2 - x1, y2 - y1)
    along, up = (x2 - x1) / length, (y2 - y1) / length
    back_x, back_y = x2 - 8 * along, y2 - 8 * up
    head = f"M{x2:.1f} {y2:.1f}L{back_x - 4 * up:.1f} {back_y - 4 * along:.1f}L{back_x + 4 * up:.1f} {back_y + 4 * along:.1f}Z"
    return line(x1, y1, back_x, back_y, color=MUTED, width=1.5, dash=dash) + f'<path d="{head}" style="fill:{MUTED}"/>'


def write(name: str, height: float, label: str, parts: Sequence[str]) -> None:
    """Each figure is one block of HTML for Markdown, so it must not have an empty line."""
    svg = (
        f'<svg viewBox="0 0 {FULL_WIDTH} {height:.0f}" role="img" aria-label="{label}" '
        'style="width:100%;max-width:860px;font-family:inherit">'
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / f"{name}.svg").write_text("\n".join([svg, *parts, "</svg>"]) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {name}.svg")


class View:
    """A part of the plane from above: `periods` of the hatch, `width` by `height` in the figure."""

    def __init__(self, x: float, y: float, width: float, height: float, periods: int, period_m: float) -> None:
        self.x, self.y, self.width, self.height = x, y, width, height
        self.periods, self.period_m = periods, period_m
        self.per_m = width / (periods * period_m)

    def at(self, along_m: float, across_m: float) -> tuple[float, float]:
        return self.x + along_m * self.per_m, self.y + 0.5 * self.height - across_m * self.per_m

    def clipped(self, name: str, parts: Iterable[str]) -> str:
        shape = f'<rect x="{self.x:.1f}" y="{self.y:.1f}" width="{self.width:.1f}" height="{self.height:.1f}"/>'
        return f'<clipPath id="{name}">{shape}</clipPath><g clip-path="url(#{name})">{"".join(parts)}</g>'

    def cells(self, solve: PlanarSolve, parts: Reals, below: str = BLUE, above: str = RED) -> str:
        """The cells of the plane, tinted by `parts`."""
        copper = solve.sheets[0].copper.astype(float)
        colors = np.tile(cell_colors(copper, parts, below, above), (self.periods, 1, 1))
        # Only the rows that show, with the line from left to right
        row_m = solve.width_m / copper.shape[1]
        rows = min(2 * math.ceil(0.5 * self.height / self.per_m / row_m), copper.shape[1])
        first = (copper.shape[1] - rows) // 2
        image = colors[:, first : first + rows].transpose(1, 0, 2)[::-1]
        height = rows * row_m * self.per_m
        return (
            f'<image x="{self.x:.1f}" y="{self.y + 0.5 * (self.height - height):.1f}" width="{self.width:.1f}" '
            f'height="{height:.1f}" preserveAspectRatio="none" style="image-rendering:pixelated" href="{png(image)}"/>'
        )

    def trace(self) -> str:
        """The edges of the trace above."""
        edges = [self.at(0.0, side * 0.5 * WIDTH_M)[1] for side in (-1, 1)]
        return "".join(line(self.x, y, self.x + self.width, y, color=STRONG, width=1.2, dash="6 4") for y in edges)

    def frame(self) -> str:
        return (
            f'<rect x="{self.x:.1f}" y="{self.y:.1f}" width="{self.width:.1f}" height="{self.height:.1f}" '
            f'fill="none" style="stroke:{FAINT}"/>'
        )

    def flow(self, solve: PlanarSolve) -> str:
        """The current of the plane, with a tenth of it between two lines."""
        parts = []
        for across in flow_lines(solve, 10):
            # Solid planes have a single cell along the line
            points = np.tile(across, self.periods * (24 if len(across) == 1 else 1))
            step_m = self.periods * self.period_m / len(points)
            along = (np.arange(-1, len(points) + 1) + 0.5) * step_m
            joined = np.concatenate([points[-1:], points, points[:1]])
            parts.append(path((self.at(x, y) for x, y in zip(along, joined)), AMBER))
        return "".join(parts)


def openings(view: View) -> str:
    """The openings of the hatch as they are designed. Bars cross at the start of a period."""
    half = 0.5 * HATCH.gap_m * math.sqrt(2.0)
    parts = []
    for i in range(-1, 2 * view.periods + 2):
        for j in range(-6, 7):
            if (i + j) % 2 == 0:
                continue
            x, y = 0.5 * i * view.period_m, 0.5 * j * view.period_m
            corners = [view.at(x + dx, y + dy) for dx, dy in ((-half, 0), (0, half), (half, 0), (0, -half))]
            parts.append("M" + "L".join(f"{px:.1f} {py:.1f}" for px, py in corners) + "Z")
    board = f"M{view.x:.1f} {view.y:.1f}h{view.width:.1f}v{view.height:.1f}h{-view.width:.1f}Z"
    return f'<path d="{board}{"".join(parts)}" fill-rule="evenodd" fill="{GRAY}" fill-opacity="{COPPER_ALPHA + 0.15}"/>'


def scale(x: float, y: float, below: str | None, above: str, ends: tuple[str, str]) -> str:
    """A bar with the colours of copper, 160 wide, with its ends named beside it."""
    values = np.linspace(-1.0 if below else 0.0, 1.0, 81)[None]
    image = png(cell_colors(np.ones_like(values), values, below or above, above))
    bar = f'<image x="{x:.1f}" y="{y - 10:.1f}" width="160" height="11" preserveAspectRatio="none" href="{image}"/>'
    return text(x - 8, y, ends[0], anchor="end", size=13) + bar + text(x + 168, y, ends[1], size=13)


# The figures


def draw_steps(hatched: PlanarSolve, solid: PlanarSolve, ohms: tuple[float, float], factors: tuple[float, float]) -> None:
    """All steps at a glance."""
    width, height, gap = 175.0, 130.0, 20.0
    xs = [i * (width + gap) for i in range(4)]
    tops = (52.0, 232.0)
    period_m = hatched.period_m
    most = float(np.abs(hatched.sheets[0].charge_c_per_m2[-1]).max())
    parts = []
    titles = (("1", "Take one period"), ("2", "Cut it into cells"), ("3", "Find the charge"), ("4", "Find the current"))
    for x, (number, title) in zip(xs, titles):
        parts.append(text(x, 18, f"{number}. {title}", color=STRONG, bold=True))
    notes = ("The hatch repeats itself", "Each is copper or opening", "Trace at 1 V, plane at 0 V", "1 A there and back")
    parts += [text(x, 38, note, size=13) for x, note in zip(xs, notes)]

    first = View(xs[0], tops[0], width, height, 3, period_m)
    bracket_y = tops[0] + height - 12
    left, right = (first.at((1 + i) * period_m, 0.0)[0] for i in range(2))
    parts.append(first.clipped("hatch-steps-1", [openings(first), first.trace()]))
    # The one in the middle, which the next picture has in cells
    parts.append(line(left, bracket_y, right, bracket_y, color=STRONG, width=2))
    parts += [line(x, bracket_y - 6, x, bracket_y + 6, color=STRONG, width=2) for x in (left, right)]
    parts.append(first.frame())

    second = View(xs[1], tops[0], width, height, 1, period_m)
    count = hatched.sheets[0].copper.shape[0]
    cell = width / count
    rules = [line(second.x + i * cell, tops[0], second.x + i * cell, tops[0] + height, width=0.6) for i in range(count + 1)]
    middle = tops[0] + 0.5 * height
    reach = math.ceil(0.5 * height / cell)
    rules += [line(second.x, middle + i * cell, second.x + width, middle + i * cell, width=0.6) for i in range(-reach, reach + 1)]
    no_charge = np.zeros(hatched.sheets[0].copper.shape)
    parts.append(second.clipped("hatch-steps-2", [second.cells(hatched, no_charge), *rules, second.trace()]))
    parts.append(second.frame())

    for row, (solve, top) in enumerate(zip((hatched, solid), tops)):
        charge = View(xs[2], top, width, height, 2, period_m)
        current = View(xs[3], top, width, height, 2, period_m)
        shown = solve.sheets[0].charge_c_per_m2[-1].astype(float) / (0.75 * most)
        nothing = np.zeros(solve.sheets[0].copper.shape)
        parts.append(charge.clipped(f"hatch-steps-3{row}", [charge.cells(solve, shown), charge.trace()]))
        parts.append(current.clipped(f"hatch-steps-4{row}", [current.cells(solve, nothing), current.flow(solve), current.trace()]))
        parts += [charge.frame(), current.frame()]
        below = top + height + 20
        parts.append(text(xs[2], below, f"C = {solve.capacitance_f_per_m[-1] * 1e12:.1f} pF/m", color=STRONG))
        parts.append(text(xs[3], below, f"L = {solve.inductance_h_per_m[-1] * 1e9:.1f} nH/m", color=STRONG))

    parts.append(arrow(xs[0] + width + 3, middle, xs[1] - 3, middle))
    parts.append(arrow(xs[1] + width + 3, middle, xs[2] - 3, middle))
    middle = tops[1] + 0.5 * height
    parts.append(text(xs[1] + width, middle - 14, "5. Do both again with a solid plane", color=STRONG, anchor="end", bold=True))
    parts.append(text(xs[1] + width, middle + 6, "In cells of the same width", anchor="end", size=13))
    parts.append(arrow(xs[1] + width + 3, middle - 4, xs[2] - 3, middle - 4))

    y = 424.0
    parts.append(line(0, y - 28, FULL_WIDTH, y - 28))
    parts.append(text(0, y, "6. Scale the 2D result by the ratios", color=STRONG, bold=True))
    impedance = math.sqrt(factors[1] / factors[0])
    parts.append(text(0, y + 20, f"{ohms[0]:.1f} Ω × √({factors[1]:.3f} / {factors[0]:.3f}) = {ohms[0] * impedance:.1f} Ω"))
    for x, name, factor in ((xs[2], "C", factors[0]), (xs[3], "L", factors[1])):
        parts.append(text(x, y, f"{name} × {factor:.3f}", color=STRONG, bold=True))
        parts.append(text(x, y + 20, "with openings / solid", size=13))
    label = "The six steps: one period, its cells, the charge and the current, both again with a solid plane, and the scaled impedance"
    write("steps", y + 28, label, parts)


def draw_rounds(solve: PlanarSolve) -> None:
    """The charge of the plane after some rounds, and how far its voltage is off."""
    width, height, gap = 175.0, 128.0, 20.0
    last = len(solve.capacitance_f_per_m) - 1
    plane = solve.sheets[0]
    most = float(np.percentile(np.abs(plane.charge_c_per_m2[-1][plane.copper > 0.99]), 99.0))
    most_v = 0.2
    tops = (76.0, 246.0)
    parts = [text(0, 66, "The charge on the plane", size=13), text(0, 236, "How far its voltage is off, which should be 0", size=13)]
    for i, round_ in enumerate((1, 2, 3, last)):
        x = i * (width + gap)
        name = f"Round {round_ + 1}" + (", the last" if round_ == last else "")
        parts.append(text(x, 18, name, color=STRONG, bold=True))
        parts.append(text(x, 38, f"C = {solve.capacitance_f_per_m[round_] * 1e12:.1f} pF/m", color=STRONG))
        errors, _ = voltage_errors(solve, round_)
        charge = plane.charge_c_per_m2[round_].astype(float)
        # The solver only aims at the voltage where a cell is all copper
        errors[plane.copper < 0.99] = 0.0
        for row, (top, shown) in enumerate(zip(tops, (charge / most, errors / most_v))):
            view = View(x, top, width, height, 2, solve.period_m)
            parts.append(view.clipped(f"hatch-rounds-{i}{row}", [view.cells(solve, shown), view.trace()]))
            parts.append(view.frame())
    y = 400.0
    parts.append(scale(50, y, None, BLUE, ("None", "Most charge")))
    parts.append(scale(356, y, BLUE, RED, (f"−{most_v} V", f"+{most_v} V or more")))
    parts.append(line(636, y - 5, 664, y - 5, color=STRONG, width=1.2, dash="6 4"))
    parts.append(text(672, y, "Trace above", size=13))
    label = "The charge on a hatched plane after rounds 2, 3, 4 and the last, and how the error of its voltage fades"
    write("rounds", y + 12, label, parts)


def draw_current(solve: PlanarSolve) -> None:
    """The current of the plane after some rounds, and the field that still goes through its copper."""
    width, height, gap = 175.0, 128.0, 20.0
    last = len(solve.inductance_h_per_m) - 1
    plane = solve.sheets[0]
    current = plane.current_a_per_m.astype(float)
    most = float(np.percentile(current[-1][plane.copper > 0.99], 99.0))
    most_t = 1e-3
    tops = (76.0, 246.0)
    parts = [text(0, 66, "The current in the plane", size=13)]
    parts.append(text(0, 236, "The magnetic field through its copper, which should be 0", size=13))
    for i, round_ in enumerate((0, 2, 4, last)):
        x = i * (width + gap)
        name = f"Round {round_ + 1}" + (", the last" if round_ == last else "")
        parts.append(text(x, 18, name, color=STRONG, bold=True))
        parts.append(text(x, 38, f"L = {solve.inductance_h_per_m[round_] * 1e9:.1f} nH/m", color=STRONG))
        flux = plane.flux_t[round_].astype(float)
        # The solver only aims at no field where a cell is all copper
        flux[plane.copper < 0.99] = 0.0
        for row, (top, shown, above) in enumerate(zip(tops, (current[round_] / most, flux / most_t), (AMBER, RED))):
            view = View(x, top, width, height, 2, solve.period_m)
            parts.append(view.clipped(f"hatch-current-{i}{row}", [view.cells(solve, shown, above=above), view.trace()]))
            parts.append(view.frame())
    y = 400.0
    parts.append(scale(50, y, None, AMBER, ("None", "Most current")))
    parts.append(scale(356, y, BLUE, RED, (f"−{most_t * 1e3:g} mT", f"+{most_t * 1e3:g} mT or more")))
    parts.append(line(636, y - 5, 664, y - 5, color=STRONG, width=1.2, dash="6 4"))
    parts.append(text(672, y, "Trace above", size=13))
    label = "The current in a hatched plane after rounds 1, 3, 5 and the last, and how the field through its copper fades"
    write("current", y + 12, label, parts)


class Plot:
    """The area of a plot, with a frame at its left and bottom."""

    def __init__(self, x: float, y: float, width: float, height: float, x_range: tuple[float, float], top: float) -> None:
        self.x, self.y, self.width, self.height, self.x_range, self.top = x, y, width, height, x_range, top

    def at(self, x: float, y: float) -> tuple[float, float]:
        start, end = self.x_range
        return self.x + (x - start) / (end - start) * self.width, self.y + self.height * (1.0 - y / self.top)

    def axes(self, title: str, note: str, ticks: Iterable[float], unit: str) -> str:
        bottom = self.y + self.height
        parts = [text(self.x, self.y - 26, title, color=STRONG, bold=True), text(self.x, self.y - 9, note, size=13)]
        parts.append(line(self.x, bottom, self.x + self.width, bottom, color=MUTED))
        ticks = list(ticks)
        for tick in ticks:
            x, _ = self.at(tick, 0.0)
            words = f"{tick:g}".replace("-", "−") + (f" {unit}" if tick == ticks[-1] else "")
            anchor = {ticks[0]: "start", ticks[-1]: "end"}.get(tick, "middle")
            parts.append(line(x, bottom, x, bottom + 4, color=MUTED))
            parts.append(text(x, bottom + 18, words, anchor=anchor, size=12))
        return "".join(parts)

    def area(self, xs: Reals, ys: Reals, color: str) -> str:
        """A line with the area below it filled."""
        points = [self.at(x, y) for x, y in zip(xs, ys)]
        bottom = self.y + self.height
        steps = "L".join(f"{x:.1f} {y:.1f}" for x, y in points)
        fill = f'<path d="M{points[0][0]:.1f} {bottom:.1f}L{steps}L{points[-1][0]:.1f} {bottom:.1f}Z" fill="{color}" fill-opacity="0.18"/>'
        return fill + path(points, color, 2.0)

    def stems(self, xs: Reals, ys: Reals, color: str) -> str:
        """A bar for each wave."""
        return "".join(
            f'<line x1="{x:.1f}" y1="{self.y + self.height:.1f}" x2="{x:.1f}" y2="{y:.1f}" stroke="{color}" stroke-width="2.5"/>'
            for x, y in (self.at(x, y) for x, y in zip(xs, ys))
        )


def draw_fft(solve: PlanarSolve) -> None:
    """From the charge across the trace to its voltage, by way of waves. With a solid plane, only the trace has cells."""
    trace = solve.sheets[1]
    charge = trace.charge_c_per_m2[-1][0].astype(float)
    voltage = trace.voltage_v[-1][0].astype(float)
    across_mm = middles(solve) / MM
    per_mm = np.fft.rfftfreq(len(charge), solve.width_m / len(charge)) * MM
    charge_waves, voltage_waves = np.fft.rfft(charge), np.fft.rfft(voltage)
    shown = (per_mm > 0.0) & (per_mm <= 6.0)
    waves = per_mm[shown]
    # What each wave of the charge becomes, from the thickness and permittivity of the layers alone
    k = 2.0 * np.pi * waves / MM
    factor = 1.0 / (EPSILON_0 * (EPSILON_R * k / np.tanh(k * HEIGHT_M) + k))
    if not np.allclose(charge_waves[shown] * factor, voltage_waves[shown], atol=1e-3 * np.abs(voltage_waves).max()):
        raise ValueError("the voltage of the solver isn't its charge times the factors of the layers")

    left, right, width, height = 0.0, 420.0, 340.0, 100.0
    tops = (46.0, 222.0, 398.0)
    near = np.abs(across_mm) <= 1.0
    parts = []
    place = Plot(left, tops[0], width, height, (-1.0, 1.0), 1.05 * charge.max())
    ticks = (-1.0, -0.5, 0.0, 0.5, 1.0)
    parts.append(place.axes("Charge", "Across the trace, most at its edges", ticks, "mm"))
    # In steps, as each cell has one number
    half_mm = 0.5 * solve.width_m / MM / len(charge)
    sides = np.stack([across_mm[near] - half_mm, across_mm[near] + half_mm], axis=1).ravel()
    parts.append(place.area(sides, np.repeat(charge[near], 2), BLUE))

    sizes = np.abs(charge_waves[shown])
    plot = Plot(right, tops[0], width, height, (0.0, 6.0), 1.05 * sizes.max())
    parts.append(plot.axes("Waves of the charge", "How strong each is, from long to short", range(0, 7, 2), "per mm"))
    parts.append(plot.stems(waves, sizes, BLUE))

    plot = Plot(right, tops[1], width, height, (0.0, 6.0), 1.05 * factor.max())
    parts.append(plot.axes("× one number for each wave", "Set by the layers. Short waves hardly count", range(0, 7, 2), "per mm"))
    parts.append(plot.area(waves, factor, GRAY))

    sizes = np.abs(voltage_waves[shown])
    plot = Plot(right, tops[2], width, height, (0.0, 6.0), 1.05 * sizes.max())
    parts.append(plot.axes("= Waves of the voltage", "Mostly long ones are left", range(0, 7, 2), "per mm"))
    parts.append(plot.stems(waves, sizes, AMBER))

    place = Plot(left, tops[2], width, height, (-1.0, 1.0), 1.1)
    parts.append(place.axes("Voltage", "1 V on the trace, and smooth beside it", ticks, "mm"))
    parts.append(place.area(across_mm[near], voltage[near], AMBER))
    for x in (-0.5 * WIDTH_M / MM, 0.5 * WIDTH_M / MM):
        for top in (tops[0], tops[2]):
            edge, _ = place.at(x, 0.0)
            parts.append(line(edge, top, edge, top + height, color=STRONG, dash="6 4"))

    between = (left + width + 12, right - 12)
    middle = 0.5 * sum(between)
    for top, ends, name in ((tops[0], between, "FFT"), (tops[2], between[::-1], "FFT back")):
        y = top + 0.5 * height
        parts.append(arrow(ends[0], y, ends[1], y))
        parts.append(text(middle, y - 10, name, color=STRONG, anchor="middle", size=13, bold=True))
    x = left + 0.5 * width
    parts.append(arrow(x, tops[0] + height + 32, x, tops[2] - 48, dash="6 4"))
    y = tops[1] + 0.5 * height
    parts.append(text(x + 14, y - 10, "The slow way:", size=13))
    parts.append(text(x + 14, y + 8, "add up what each cell", size=13))
    parts.append(text(x + 14, y + 26, "does to each other one", size=13))
    label = "The charge across a trace becomes waves, each is multiplied by one number, and the waves turn back into the voltage"
    write("fft", tops[2] + height + 26, label, parts)


def draw_convergence(hatched: PlanarSolve, solid: PlanarSolve) -> None:
    """The worst voltage of the copper after each round."""
    left, top, width, height = 74.0, 34.0, 560.0, 240.0
    rounds = len(hatched.capacitance_f_per_m)
    decades = 6

    def at(round_: int, volts: float) -> tuple[float, float]:
        down = min(-math.log10(max(volts, 1e-12)) / decades, 1.0)
        return left + (round_ - 1) / (rounds - 1) * width, top + down * height

    parts = [text(0, 14, "How far the voltage of the copper is off at most", color=STRONG, bold=True)]
    for decade, name in enumerate(("1 V", "0.1 V", "10 mV", "1 mV", "0.1 mV", "0.01 mV", "0.001 mV")):
        y = top + decade / decades * height
        parts += [line(left, y, left + width, y), text(left - 10, y + 4, name, anchor="end", size=13)]
    for round_ in range(1, rounds + 1):
        parts.append(text(at(round_, 1.0)[0], top + height + 20, str(round_), anchor="middle", size=13))
    parts.append(text(left + 0.5 * width, top + height + 42, "Round", anchor="middle", size=13))
    for solve, color, name in ((hatched, BLUE, "Hatched plane"), (solid, AMBER, "Solid plane")):
        errors = [voltage_errors(solve, i)[1] for i in range(len(solve.capacitance_f_per_m))]
        points = [at(i + 1, volts) for i, volts in enumerate(errors)]
        parts.append(path(points, color, 2.0))
        for i, ((x, y), volts) in enumerate(zip(points, errors)):
            farads = solve.capacitance_f_per_m[i] * 1e12
            off = f"{1e3 * volts:.2g} mV" if volts >= 10.0**-decades else "less than 0.001 mV"
            hover = f"{name}, round {i + 1}: {off} off, C = {farads:.1f} pF/m"
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{color}" stroke-width="1.5" style="stroke:var(--vp-c-bg)"><title>{hover}</title></circle>')
        # Too small for the numbers that the solver gives
        ending = name + (", less than this" if errors[-1] < 10.0**-decades else "")
        x, y = points[-1]
        parts.append(text(x + 12, y - 8 if errors[-1] < 10.0**-decades else y + 4, ending, color=STRONG, size=13))
    label = f"The error of the voltage falls below a tenth of a millivolt in {rounds} rounds with a hatched plane, and in fewer with a solid one"
    write("convergence", top + height + 50, label, parts)


def main() -> None:
    solid_line, hatched_line = example()
    pictures = transmission_line_2d.hatch_pictures(hatched_line)
    hatched, solid = pictures.hatched, pictures.solid
    before, after = (transmission_line_2d.solve(config).tem.z0_ohms for config in (solid_line, hatched_line))
    if before is None or after is None:
        raise ValueError("the example is a single trace, so it has one impedance")
    draw_steps(hatched, solid, (before, after), (pictures.capacitance_factor, pictures.inductance_factor))
    draw_rounds(hatched)
    draw_current(hatched)
    draw_fft(solid)
    draw_convergence(hatched, solid)


if __name__ == "__main__":
    main()
