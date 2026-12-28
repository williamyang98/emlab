"""Type stubs for the compiled `em_lab._native.transmission_line_2d`. Lengths are in metres."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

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
    `mesher` replaces `mesher(config)`, for example to refine around an added shape.

    The cross-section always has solid planes. For hatched ones, `tem` also has what their openings
    change, which a planar solver works out for one period of the hatch. The fields don't, and the
    loss of the copper isn't known then."""


class LineLoss:
    """How much weaker a wave gets for each metre of a line, at each of `freqs_hz`."""

    @property
    def freqs_hz(self) -> NDArray[np.float64]: ...
    @property
    def total_db_per_m(self) -> NDArray[np.float64]: ...
    @property
    def dielectric_db_per_m(self) -> NDArray[np.float64]:
        """What the dielectrics take, from the `loss_tangent` of each layer."""
    @property
    def copper_db_per_m(self) -> NDArray[np.float64]:
        """What the copper takes on top, the ground included. 0 without a `copper_roughness_m`."""


def loss(config: LineConfig, results: TemResults2d, freqs_hz: ArrayLike) -> LineLoss:
    """The loss of `config`, or of its differential mode, from what `solve(config)` gave.

    Solves nothing again, so `config` can also have another `copper_roughness_m` than the one that
    was solved. Below about 50 MHz the current goes deeper into the copper than this takes into
    account."""
