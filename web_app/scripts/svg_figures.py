"""What the scripts that draw figures of the docs share.

A doc includes the SVGs, so that their text follows the theme of the page. Pictures of cells are
see-through where there is nothing, which works on a light and on a dark page.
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

Reals = NDArray[np.float64]

SVGS = Path(__file__).resolve().parents[1] / "docs" / "svgs"
FULL_WIDTH = 760
GRAY, BLUE, RED, AMBER = "#8a8f98", "#3b82f6", "#e5484d", "#d08700"
STRONG, MUTED, FAINT = "var(--vp-c-text-1)", "var(--vp-c-text-2)", "var(--vp-c-divider)"


def rgb(color: str) -> Reals:
    return np.array([int(color[i : i + 2], 16) for i in (1, 3, 5)], dtype=float)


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


def write(folder: str, name: str, height: float, label: str, parts: Sequence[str]) -> None:
    """Each figure is one block of HTML for Markdown, so it must not have an empty line."""
    svg = (
        f'<svg viewBox="0 0 {FULL_WIDTH} {height:.0f}" role="img" aria-label="{label}" '
        'style="width:100%;max-width:860px;font-family:inherit">'
    )
    output = SVGS / folder
    output.mkdir(parents=True, exist_ok=True)
    (output / f"{name}.svg").write_text("\n".join([svg, *parts, "</svg>"]) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {folder}/{name}.svg")
