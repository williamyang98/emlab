"""Type stubs for the compiled `em_lab._native.transmission_line_2d`. Lengths are in metres."""

from __future__ import annotations

from .electrostatic_2d import (
    ContinuousScene2d,
    DiscreteScene2d,
    Mesher2d,
    MeshReport2d,
    TemResults2d,
)
from .line_design import LineConfig


def build(config: LineConfig) -> ContinuousScene2d:
    """The cross-section: net `gnd`, and `sig` or (for a pair) `sig_p` and `sig_n`. The top of the
    plane below the signal is at `y = 0`, or that of the lower signal layer without such a plane."""


def mesher(config: LineConfig) -> Mesher2d:
    """The mesher that `mesh` and `solve` use."""


def mesh(config: LineConfig) -> tuple[ContinuousScene2d, DiscreteScene2d, MeshReport2d]:
    """`build` and `mesher` in one."""


def solve(
    config: LineConfig,
    *,
    scene: ContinuousScene2d | None = None,
    mesher: Mesher2d | None = None,
) -> TemResults2d:
    """Meshes and solves a line's cross-section. Releases the GIL.

    Pass `scene` to solve your own version of `build(config)`, with shapes added or carved away.
    Connect added copper to one of its nets: another net would turn the line into a coupled one.
    `mesher` replaces `mesher(config)`, for example to refine around an added shape."""
