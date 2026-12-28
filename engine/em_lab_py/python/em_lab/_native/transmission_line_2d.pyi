"""Type stubs for the compiled `em_lab._native.transmission_line_2d`. Lengths are in metres."""

from __future__ import annotations

from typing import Literal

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

    The cross-section always has solid planes. For hatched ones, `tem` and `squares_per_m` also
    have what their openings change, which a planar solver works out for one period of the hatch.
    The fields and `loss_tangent` don't."""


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


class SheetPicture:
    """One layer of copper from above. `copper` is indexed `[along the line, across it]`, and the others
    `[round, along, across]`. The charge and the current take a different number of rounds."""

    @property
    def place(self) -> Literal["plane_below", "traces", "plane_above"]: ...
    @property
    def copper(self) -> NDArray[np.float32]:
        """The part of each cell that is copper."""
    @property
    def charge_c_per_m2(self) -> NDArray[np.float32]:
        """After each round, with 1 V on the trace. Both faces of the copper together."""
    @property
    def voltage_v(self) -> NDArray[np.float32]:
        """What all charge makes, after each round. It gets to 1 V on the trace, and 0 on the planes.
        Without a solid plane, all copper can be off by the same voltage on the way. That changes no
        capacitance, and is left out."""
    @property
    def stream_a(self) -> NDArray[np.float32]:
        """The current flows along the contours of this, with 1 A along the trace. As much flows
        between two cells as it differs between them. After each round."""
    @property
    def current_a_per_m(self) -> NDArray[np.float32]:
        """How much current flows in each cell after each round, per metre across it."""
    @property
    def flux_t(self) -> NDArray[np.float32]:
        """The magnetic field through the sheet after each round, with 1 A along the trace. The solver
        moves the current until none goes through copper."""


class PlanarSolve:
    """The charge and the current of a line from above, for one period of the hatch."""

    @property
    def period_m(self) -> float:
        """What the cells cover along the line. With solid planes, that is a single cell."""
    @property
    def width_m(self) -> float:
        """What they cover across it, with the middle of the line in the middle."""
    @property
    def sheets(self) -> list[SheetPicture]:
        """The traces and the planes right below and above them, from the bottom up."""
    @property
    def capacitance_f_per_m(self) -> NDArray[np.float64]:
        """After each round of the charge."""
    @property
    def inductance_h_per_m(self) -> NDArray[np.float64]:
        """After each round of the current."""


class HatchPictures:
    """What a line with hatched planes looks like from above, and the same line with solid ones."""

    @property
    def hatched(self) -> PlanarSolve: ...
    @property
    def solid(self) -> PlanarSolve: ...
    @property
    def capacitance_factor(self) -> float:
        """How much of the capacitance is left with the openings. `solve` scales its result by it."""
    @property
    def inductance_factor(self) -> float:
        """How much larger the inductance is with the openings."""


def hatch_pictures(config: LineConfig, *, even: bool = False) -> HatchPictures:
    """Solves a line with a hatched plane from above, and keeps the charge and the current.

    For a pair they are of the odd mode, with −1 V and −1 A on the second trace, or of the `even`
    one. `solve` has the impedance. Raises `ValueError` if all planes are solid. Releases the GIL."""
