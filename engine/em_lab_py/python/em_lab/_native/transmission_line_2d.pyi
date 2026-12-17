"""Type stubs for the compiled `em_lab._native.transmission_line_2d`. Lengths are in metres."""

from __future__ import annotations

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
        resolution_m: float = ...,
        max_cell_m: float = ...,
        max_ratio: float = ...,
        air_below_m: float = ...,
        air_above_m: float = ...,
        side_margin_m: float = ...,
    ) -> TransmissionLine2dConfig:
        """Fields left out are those of `microstrip_50ohm_fr4()`.

        - `signal_layer_index` picks the layer of `stackup` with the trace. Left out, it moves to
          the first signal layer if the current layer is not one in a new `stackup`.
        - `width_m` is the width at the bottom of each trace, and `gap_m` the space between the two
          traces of a differential pair (`None` for a single trace).
        - `etch_angle_deg` (90 for a rectangular trace) or `top_width_m`, not both, sets the sides
          of the trace.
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
        resolution_m: float = ...,
        max_cell_m: float = ...,
        max_ratio: float = ...,
        air_below_m: float = ...,
        air_above_m: float = ...,
        side_margin_m: float = ...,
    ) -> TransmissionLine2dConfig:
        """A copy with the given fields changed."""
    @staticmethod
    def microstrip_50ohm_fr4() -> TransmissionLine2dConfig: ...
    @staticmethod
    def microstrip_trapezoid_50ohm_fr4() -> TransmissionLine2dConfig: ...
    @staticmethod
    def diff_microstrip_100ohm_fr4() -> TransmissionLine2dConfig: ...
    @staticmethod
    def stripline_50ohm_fr4() -> TransmissionLine2dConfig: ...
    @staticmethod
    def diff_stripline_100ohm_fr4() -> TransmissionLine2dConfig: ...
    @staticmethod
    def gcpw_50ohm_fr4() -> TransmissionLine2dConfig:
        """A grounded coplanar waveguide."""
    @staticmethod
    def presets() -> list[TransmissionLine2dConfig]:
        """Every preset above."""
    @staticmethod
    def common_setups() -> list[TransmissionLine2dConfig]:
        """The common structures on a typical board, each close to 50 ohm, or 100 ohm for a pair:
        microstrips under solder mask, then striplines, all with etched sides."""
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
    def is_coupled(self) -> bool:
        """Whether this is a differential pair."""
    def analytics(
        self,
    ) -> (
        MicrostripAnalytics
        | CoupledMicrostripAnalytics
        | StriplineAnalytics
        | CoupledStriplineAnalytics
        | None
    ):
        """The textbook formula for this line, or `None` if none covers it: coplanar guards, a
        covered microstrip, or a pair that is not centred between its planes. It takes the trace as
        rectangular and `width_m` wide, whatever its etch."""
    def build(self) -> ContinuousScene2d:
        """The cross-section: net `gnd`, and `sig` or (for a pair) `sig_p` and `sig_n`. The top of
        the plane below the signal is at `y = 0`."""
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
