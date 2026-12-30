"""Type stubs for the compiled `em_lab._native.planar_mom`. Lengths are in metres."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
from numpy.typing import NDArray


class PlanarHatch:
    """The bars of a hatched plane, with square openings between them."""

    def __new__(
        cls,
        bar_m: float,
        gap_m: float,
        angle_deg: float = 45.0,
        shift_m: float = 0.0,
        thickness_m: float = 0.0,
    ) -> PlanarHatch:
        """As in `em_lab.line_design.PlaneHatch`: bars at 45 or 0 degrees to the line, and `shift_m`
        from where they cross to `y = 0`. The copper is `thickness_m` thick, on the side away from
        the traces."""
    @property
    def bar_m(self) -> float: ...
    @property
    def gap_m(self) -> float: ...
    @property
    def angle_deg(self) -> float: ...
    @property
    def shift_m(self) -> float: ...
    @property
    def thickness_m(self) -> float: ...
    def __eq__(self, other: object, /) -> bool: ...


class PlanarLayer:
    """One layer of the board."""

    @staticmethod
    def dielectric(thickness_m: float, epsilon_r: float) -> PlanarLayer: ...
    @staticmethod
    def solid_plane() -> PlanarLayer: ...
    @staticmethod
    def hatched_plane(hatch: PlanarHatch) -> PlanarLayer: ...
    @staticmethod
    def strips() -> PlanarLayer:
        """Where the `strips` of the line are."""
    @property
    def kind(self) -> Literal["dielectric", "solid_plane", "hatched_plane", "strips"]: ...
    @property
    def thickness_m(self) -> float | None:
        """Of a dielectric."""
    @property
    def epsilon_r(self) -> float | None:
        """Of a dielectric."""
    @property
    def hatch(self) -> PlanarHatch | None:
        """Of a hatched plane."""
    def __eq__(self, other: object, /) -> bool: ...


class Strip:
    """Straight copper on the layer of the traces."""

    def __new__(cls, left_m: float, right_m: float, *, is_signal: bool = False) -> Strip:
        """From one `y` to the other. `is_signal` makes it a trace. Others are at ground all along the
        line, and go on for ever if one end is infinite."""
    @property
    def left_m(self) -> float: ...
    @property
    def right_m(self) -> float: ...
    @property
    def is_signal(self) -> bool: ...
    def __eq__(self, other: object, /) -> bool: ...


class PlanarLine:
    """A line and its board, for the solver with flat sheets of copper. Immutable, and always valid.

    `transmission_line_2d.planar` makes one from a `LineConfig`."""

    def __new__(
        cls,
        layers: Sequence[PlanarLayer],
        strips: Sequence[Strip],
        *,
        plane_strips_m: Sequence[tuple[float, float]] = ...,
        strip_thickness_m: float = ...,
        cell_m: float | None = ...,
        width_m: float | None = ...,
    ) -> PlanarLine:
        """- `layers` go from the bottom to the top, with air below and above them. There must be a
          dielectric between two layers of copper, whose thickness is that from the one to the other.
        - `strips` go from left to right: one trace or two, and any ground beside them.
        - `plane_strips_m` is straight copper over the openings of every hatched plane, from where to
          where across the line. Those that link the vias of guards are here.
        - `strip_thickness_m` is that of the copper of `strips`.
        - `cell_m` is the size of the cells, and `width_m` how much of the line they cover from side
          to side, after which it repeats. `None` is what the line needs."""
    def replace(
        self,
        *,
        layers: Sequence[PlanarLayer] = ...,
        strips: Sequence[Strip] = ...,
        plane_strips_m: Sequence[tuple[float, float]] = ...,
        strip_thickness_m: float = ...,
        cell_m: float | None = ...,
        width_m: float | None = ...,
    ) -> PlanarLine:
        """A copy with the given fields changed."""
    def with_solid_planes(self) -> PlanarLine:
        """A copy without any openings."""
    @property
    def layers(self) -> list[PlanarLayer]: ...
    @property
    def strips(self) -> list[Strip]: ...
    @property
    def plane_strips_m(self) -> list[tuple[float, float]]: ...
    @property
    def strip_thickness_m(self) -> float: ...
    @property
    def cell_m(self) -> float | None: ...
    @property
    def width_m(self) -> float | None: ...
    @property
    def is_hatched(self) -> bool: ...
    def hatch_effect(self) -> HatchEffect:
        """What the hatched planes do to the line, and the charge and the current that say so. Solves it
        with them and with solid ones. Releases the GIL."""
    def matrices(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """The capacitance (F/m) and inductance (H/m) of the traces over ground, `[row, column]` in the
        order of the strips, with flat copper. That has less of the first and more of the second than
        real copper, so `hatch_effect` is more useful. Releases the GIL."""
    def __eq__(self, other: object, /) -> bool: ...


class ModeFactors:
    """How many times as large a mode's values are with hatched planes as with solid ones."""

    @property
    def capacitance(self) -> float: ...
    @property
    def inductance(self) -> float: ...
    @property
    def impedance(self) -> float: ...
    @property
    def eps_eff(self) -> float: ...
    def __eq__(self, other: object, /) -> bool: ...


class HatchEffect:
    """A line with hatched planes, to the same line over solid ones.
    `transmission_line_2d.with_hatches` puts it on top of results for solid planes."""

    @property
    def signal(self) -> ModeFactors:
        """Of a single trace, or of the odd mode of a pair."""
    @property
    def even(self) -> ModeFactors | None:
        """Of the even mode of a pair."""
    @property
    def copper_loss(self) -> float | None:
        """How much more is lost in all copper by the current of `signal`. `None` if some copper has no
        thickness."""
    @property
    def pictures(self) -> HatchPictures:
        """The charge and the current that all of this comes from."""


class SheetPicture:
    """One layer of copper from above. Arrays are indexed `[along the line, across it]`."""

    @property
    def place(self) -> Literal["plane_below", "traces", "plane_above"]: ...
    @property
    def copper(self) -> NDArray[np.float32]:
        """The part of each cell that is copper."""
    @property
    def charge_c_per_m2(self) -> NDArray[np.float32]:
        """With 1 V on the trace. Both faces of the copper together."""
    @property
    def voltage_v(self) -> NDArray[np.float32]:
        """What all charge makes: 1 V on the trace, 0 on the planes, and something between in the
        openings."""
    @property
    def stream_a(self) -> NDArray[np.float32]:
        """The current flows along the contours of this, with 1 A along the trace. As much flows
        between two cells as it differs between them."""
    @property
    def current_a_per_m(self) -> NDArray[np.float32]:
        """How much current flows in each cell, per metre across it."""
    @property
    def flux_t(self) -> NDArray[np.float32]:
        """The magnetic field through the sheet, with 1 A along the trace. Hardly any goes through
        copper."""


class PlanarSolve:
    """The charge and the current of a line from above, in one mode and for one period of the hatch.
    For the odd mode of a pair, the second trace has −1 V and −1 A. All copper is flat."""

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
    def capacitance_f_per_m(self) -> float: ...
    @property
    def inductance_h_per_m(self) -> float: ...
    @property
    def charge_rounds(self) -> int:
        """How many rounds the solver took until the charge was right, for the slowest piece of copper."""
    @property
    def current_rounds(self) -> int:
        """The same for the current."""


class ModePictures:
    """A line with hatched planes, and the same line with solid ones. The ratios of their capacitance and
    inductance are the `ModeFactors` before these are corrected for the thickness of the copper."""

    @property
    def hatched(self) -> PlanarSolve: ...
    @property
    def solid(self) -> PlanarSolve: ...


class HatchPictures:
    """What a line with hatched planes looks like from above."""

    @property
    def line(self) -> PlanarLine:
        """What was solved."""
    @property
    def signal(self) -> ModePictures:
        """Of a single trace, or of the odd mode of a pair."""
    @property
    def even(self) -> ModePictures | None:
        """Of the even mode of a pair."""
