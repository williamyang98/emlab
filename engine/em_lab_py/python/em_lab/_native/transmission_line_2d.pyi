"""Type stubs for the compiled `em_lab._native.transmission_line_2d`. Lengths are in metres."""

from __future__ import annotations

from typing import Literal, TypeAlias

from .electrostatic_2d import (
    ContinuousScene2d,
    DiscreteScene2d,
    Mesher2d,
    MeshReport2d,
    TemResults2d,
)
from .pcb_stackup import PcbStackup
from .rf_math import (
    CoupledMicrostripAnalytics,
    CoupledStriplineAnalytics,
    MicrostripAnalytics,
    StriplineAnalytics,
)

LinePreset: TypeAlias = Literal[
    "microstrip_single",
    "microstrip_differential",
    "microstrip_coplanar_single",
    "microstrip_coplanar_differential",
    "stripline_single",
    "stripline_differential",
    "stripline_coplanar_single",
    "stripline_coplanar_differential",
    "microstrip_broadside_pair",
    "microstrip_broadside_mirrored_pair",
    "microstrip_broadside_coplanar_pair",
    "microstrip_broadside_mirrored_coplanar_pair",
    "stripline_broadside_pair",
    "stripline_broadside_mirrored_pair",
    "stripline_broadside_coplanar_pair",
    "stripline_broadside_mirrored_coplanar_pair",
]


class CoplanarGuard2d:
    """Copper on the signal layer held at ground, on both sides of the trace or pair."""

    def __new__(cls, gap_m: float, guard_width_m: float | None = None) -> CoplanarGuard2d:
        """`gap_m` away from the signal, and `guard_width_m` wide or (`None`) to the board's
        edge, both at the bottom of the copper. The sides slope like the trace's."""
    @property
    def gap_m(self) -> float: ...
    @property
    def guard_width_m(self) -> float | None: ...
    def __eq__(self, other: object, /) -> bool: ...


class TransmissionLine2dConfig:
    """A trace or differential pair on one layer of a `PcbStackup`. Immutable, and always valid: an
    impossible geometry raises `ValueError` when it is made."""

    def __new__(
        cls,
        *,
        label: str = ...,
        stackup: PcbStackup = ...,
        signal_layer_index: int = ...,
        width_m: float = ...,
        gap_m: float | None = ...,
        etch_angle_deg: float = ...,
        top_width_m: float = ...,
        coplanar_guard: CoplanarGuard2d | None = ...,
        broadside_offset_m: float | None = ...,
        resolution_m: float = ...,
        max_cell_m: float = ...,
        max_ratio: float = ...,
        air_below_m: float = ...,
        air_above_m: float = ...,
        side_margin_m: float = ...,
    ) -> TransmissionLine2dConfig:
        """Fields left out are those of a bare 50 ohm microstrip: a 1.48 mm trace on 0.8 mm of FR-4
        over ground. `from_preset()` has other lines to start from.

        - `signal_layer_index` picks the layer of `stackup` with the trace. Left out, it moves to
          the first signal layer if the current layer is not one in a new `stackup`.
        - `width_m` is the width at the bottom of each trace, and `gap_m` the space between the two
          traces of a differential pair (`None` for a single trace).
        - `etch_angle_deg` (90 for a rectangular trace) or `top_width_m`, not both, sets the sides
          of the trace.
        - `broadside_offset_m` puts the same copper on both of the two signal layers that `stackup`
          must have, with no plane between them, and moves the lower one that far sideways. One
          trace per layer makes a pair, `+` above `-`. A pair on each layer (with `gap_m`) is
          mirrored, so that opposite polarities face each other. Planes are then optional, and
          unless you set `air_below_m` or `air_above_m`, a side without one gets enough air.
          `to_broadside()` adds the second layer for you.
        - `resolution_m` is the cell size around the traces. Scale it, and `side_margin_m` and
          `air_above_m`, with the geometry.
        """
    def replace(
        self,
        *,
        label: str = ...,
        stackup: PcbStackup = ...,
        signal_layer_index: int = ...,
        width_m: float = ...,
        gap_m: float | None = ...,
        etch_angle_deg: float = ...,
        top_width_m: float = ...,
        coplanar_guard: CoplanarGuard2d | None = ...,
        broadside_offset_m: float | None = ...,
        resolution_m: float = ...,
        max_cell_m: float = ...,
        max_ratio: float = ...,
        air_below_m: float = ...,
        air_above_m: float = ...,
        side_margin_m: float = ...,
    ) -> TransmissionLine2dConfig:
        """A copy with the given fields changed."""
    def to_broadside(self, offset_m: float = 0.0) -> TransmissionLine2dConfig:
        """A copy with broadside traces, and a second signal layer for them if `stackup` has only
        one. Between planes, that goes above the lower plane. Otherwise it replaces the plane
        below."""
    def without_broadside(self) -> TransmissionLine2dConfig:
        """A copy with only the upper layer's traces of broadside ones. The lower signal layer
        becomes ground."""
    @staticmethod
    def from_preset(name: LinePreset) -> TransmissionLine2dConfig:
        """The preset called `name`, as in `presets()`."""
    @staticmethod
    def presets() -> dict[LinePreset, TransmissionLine2dConfig]:
        """The common structures on a typical FR-4 board by name, the same as in the app. Each is
        close to 50 ohm, or 100 ohm for a pair. Only broadside mirrored pairs are close to 50 ohm
        too, because each of their nets has two traces. All have etched sides, and the microstrips
        lie under solder mask."""
    @property
    def label(self) -> str: ...
    @property
    def stackup(self) -> PcbStackup: ...
    @property
    def signal_layer_index(self) -> int: ...
    @property
    def width_m(self) -> float:
        """Width at the bottom of each trace."""
    @property
    def gap_m(self) -> float | None:
        """Edge-to-edge gap of a differential pair, or `None` for a single trace."""
    @property
    def etch_angle_deg(self) -> float:
        """Angle of the trace's sides to the board: 90 for a rectangular trace."""
    @property
    def top_width_m(self) -> float:
        """Width at the top of each trace."""
    @property
    def coplanar_guard(self) -> CoplanarGuard2d | None: ...
    @property
    def broadside_offset_m(self) -> float | None:
        """How far the lower of two broadside layers is moved sideways, or `None` without broadside
        traces."""
    @property
    def resolution_m(self) -> float: ...
    @property
    def max_cell_m(self) -> float: ...
    @property
    def max_ratio(self) -> float: ...
    @property
    def air_below_m(self) -> float: ...
    @property
    def air_above_m(self) -> float: ...
    @property
    def side_margin_m(self) -> float: ...
    @property
    def has_ground(self) -> bool:
        """Whether any conductor is ground. Only broadside traces can do without, and then have no
        even or common mode."""
    @property
    def is_coupled(self) -> bool:
        """Whether this is a differential pair, on one layer or broadside."""
    def analytics(
        self,
    ) -> (
        MicrostripAnalytics
        | CoupledMicrostripAnalytics
        | StriplineAnalytics
        | CoupledStriplineAnalytics
        | None
    ):
        """The textbook formula for this line, or `None` if none covers it: coplanar guards,
        broadside traces, a covered microstrip, or a pair that is not centred between its planes. It takes the trace as
        rectangular and `width_m` wide, whatever its etch."""
    def build(self) -> ContinuousScene2d:
        """The cross-section: net `gnd`, and `sig` or (for a pair) `sig_p` and `sig_n`. The top of
        the plane below the signal is at `y = 0`, or that of the lower signal layer without such
        a plane."""
    def mesher(self) -> Mesher2d:
        """The mesher that `mesh` and `solve` use."""
    def mesh(self) -> tuple[ContinuousScene2d, DiscreteScene2d, MeshReport2d]: ...
    def __eq__(self, other: object, /) -> bool: ...


def solve(
    config: TransmissionLine2dConfig,
    *,
    scene: ContinuousScene2d | None = None,
    mesher: Mesher2d | None = None,
) -> TemResults2d:
    """Meshes and solves a line's cross-section. Releases the GIL.

    Pass `scene` to solve your own version of `config.build()`, with shapes added or carved away.
    Connect added copper to one of its nets: another net would turn the line into a coupled one.
    `mesher` replaces `config.mesher()`, for example to refine around an added shape."""
